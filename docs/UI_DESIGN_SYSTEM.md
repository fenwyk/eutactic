# `eutactic` — UI Design System & Outside-In UX Guide

This document defines the visual language, interaction architecture, layout invariants, and verification gates for `eutactic-app` (and the public CLI/library ergonomics of `eutactic-core`, `eutactic-phys`, and `eutactic-cad`). It synthesizes the consumer contracts of `../lumina-ui` (`DESIGN_GUIDE.md`, `UX_PATTERNS.md`, `LAYOUT_PATTERNS.md`), `../lumina-builder` (`DESIGN_SYSTEM.md`), and outside-in workflow design so the workbench feels considered from the first commit instead of requiring a retrofit pass.

---

## 1. Philosophy & Visual Identity

1. **The 3D atomic viewport is the hero.** Chrome is a quiet, recessive metrology optical bench; the atoms, bonds, clearances, and crystal planes command attention.
2. **Precision optical-bench identity (`LatticeTheme`).** Both `eutactic` and sibling `../steric` share the unified **Lattice** theme (`src/theme.rs`, implementing `lumina_ui::Theme` with **Lattice Dark**, **Lattice Light**, and WCAG AAA **High Contrast Dark/Light** variants wired into `ThemeContext::with_high_contrast`). Machined mineral graphite (`#11161D` / `#181F28` / `#10151C`) in Dark mode and cleanroom silica quartz (`#E4EBF1` / `#F4F7FA` / `#FFFFFF`) in Light mode keep the suite unmistakably distinct from `lumina-builder`'s warm stone/amber Studio theme and stock Frosted/Obsidian blue.
3. **Color is punctuation, not prose.**
   - **Chrome & 3D selection accent:** **Optical Interferometer Teal** (`#38C6D4` dark / `#0A7382` light) appears *only* for primary actions (`Export…`), active tab/lens states, focus rings, toggles, etched suite emblems, and 3D atom/rod selection halos. In Light mode, `#0A7382` clears WCAG AA for both white button ink (`5.5:1`) and text/icons on quartz surfaces (`5.2:1`).
   - **Why Optical Teal works cleanly for both `eutactic` and `steric`:** CPK elements (`C` charcoal, `H` ivory, `Si` tan, `O` crimson, `N` cobalt, `S` gold, `F` emerald), `steric` rod roles (brushed titanium, brass interlock knobs, emerald logic-HIGH, cobalt input-HIGH), and the unified 4-stop Cryo-to-Thermal strain/heat ramp (`#2C3B4E → #2B9EB3 → #EAB348 → #F25C54`) sit on the calibrated optical-bench stage (`#0B0F14` dark / `#ECF1F6` light) with zero chromatic collision.
   - **Machined geometry & motion:** Chamfered `3px` controls (`ControlShape::Rounded { radius: 3.0 }`), `4px` panels, `2px` badges/chips, `ElevationStyle::Tonal` with crisp `1px` hairlines (`>= 3.3:1` control rims), recessed `Outlined` inputs, and critically damped `180ms` motion (`spring_bounce: 0.0`).
   - **Semantic status colors** (`error`, `warning`, `success`) are reserved exclusively for Atomic DRC / DFM findings, budget/circuit-breaker alerts, and export verification—never decoration.
4. **Taste lives in defaults, not documentation.** Launching `eutactic-app` with zero arguments boots straight into a sunlit, DRC-clean **Heteroatomic Strained-Shell Bearing** with Lattice Dark chrome, calibrated optical-bench lighting, balanced 3-pane layout, tabular-numeral readouts, and immediate orbit/cutaway/rotation scrub.

---

## 2. Token, Typography & Iconography Rules

- **Zero hardcoded hex colors in widget code.** Every chrome surface, border, and label resolves through `theme.colors()` (`surface`, `surface_elevated`, `background`, `border`, `text`, `text_secondary`, `text_tertiary`, `primary`, `error`, `warning`, `success`). Use `StyleOverride::new().background_overlay(colors.hover_overlay)` / `.background_overlay(colors.press_overlay)` for hover/press tints.
- **Spacing scale only (`Space::Xs..Xxl`).** No arbitrary pixel literals (`13.0`, `7.0`) in layouts. Use `Space::Px(0.0)` solely where chrome sits flush against 1px panel dividers.
- **Type ramp, never `.font_size(...)` literals:**
  - Use `label(..).heading()`, `.subheading()`, `.body()`, `.caption()`, `.secondary()`, `.tertiary()` and `TextDensity::Compact` / `with_control_size(ControlSize::Small, || ...)` for dense inspectors and DRC tables.
  - **UI magnification (`SizePreset`):** Respect the user's 4-tier magnification setting (`Compact 100%` / `Default 117%` / `Large 133%` / `Extra Large 150%`, adjustable via `Preferences`, `View → UI Size`, status bar `UI: 100%`, `⌘]`/`⌘[`/`⌘0`, `⌘K`, or `--ui-size`). Scale explicit SVG icon sizes and fixed chrome widths through `theme::scaled_px(...)` / `theme::text_scaled_px(...)` and bound modal dimensions via `theme::clamped_dialog_size(...)` so icon-only segmented controls, toolbars, inspectors, and dialogs stay unclipped at `150%`.
  - Every numeric readout (coordinates in `Å`/`nm`, atom counts, bond angles, clearances, strain energies, frame timings) uses `.monospace().tabular_nums()` so values stay rock-steady during slider scrubbing.
- **Vector icons only (`src/icons.rs`).** Outlined `1.5px` stroke Lucide-style SVGs (`20px` toolbar, `16px` inline/tree/DRC). Never fall back to emoji or raw Unicode glyphs (`▶`, `✕`, `⚠`, `●`, `☰`, `⇄`, `◇`).
- **Tooltips everywhere meaning isn't explicit.** Every icon-only toolbar button, compact DRC pill, truncated path, and disabled control with a precondition carries a `Tooltip` showing live `ActionRegistry` shortcuts (never hardcoded `"⌘"` or `"Ctrl+"` strings).

---

## 3. Workspace Layout & `lumina-ui` Structural Invariants

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Menu Bar (native macOS / drawn Linux & Windows)                        │
├─────────────────────────────────────────────────────────────────────────┤
│  Lattice Toolbar (Emblem · Preset · Lenses · Relax · MD · Export)       │
├───────────────┬─────────────────────────────────────┬───────────────────┤
│ Assembly Tree │                                     │ Inspector         │
│ & Parts       │          3D Atomic Viewport         │  · Parameters     │
│               │     (wgpu 31 foreign_viewport,      │  · Surface Chem   │
│               │      zero CPU texture readback)     │  · Kinematic Mate │
│               │                                     │  · Selected Atom  │
├───────────────┴─────────────────────────────────────┴───────────────────┤
│  Collapsible Bottom Drawer (Atomic DRC · Build Stats · [M2: PMF Plot])  │
├─────────────────────────────────────────────────────────────────────────┤
│  Status Bar (24px: Atoms · DRC Pill · Units nm/Å · Theme · FPS)         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Mandatory `lumina-ui` Layout & Reactivity Rules

1. **Use `columns([...])` (`AlignItems::Stretch`) for multi-column panes** (sidebars, 3D viewport + inspector, modal split bodies); reserve `hstack([...])` (`AlignItems::Center`) for inline toolbar and form rows.
2. **Viewport container contract:** The 3D `foreign_viewport` host sets `Position::Relative`, `flex(1.0)`, `min_width(0.0)`, `min_height(0.0)`, and `Overflow::Hidden` inside a `columns([...])` parent so it stretches cleanly and never collapses or bleeds overlays onto siblings.
3. **Scrollable regions:** Keep sticky panel headers, search bars, 1px dividers, and modal headers/footers as `.no_shrink()` (`flex_shrink(0.0)`) siblings **above/below** `scroll_view(...)`. Wrap custom scroll hosts with `.flex_grow(1.0).min_width(0.0).min_height(0.0).overflow(Overflow::Hidden)`.
4. **Reactive boundaries:** Top-level `build()` runs once. Wrap dynamic chrome (`MenuBar`, toolbar preset/lens/export enabled state, DRC status pill, status bar) in `component("...", ...)` reading signals.
5. **Avoid the `disclosure_group` + bare `component(...)` jitter trap:** Never return a bare `component(...)` directly as a `disclosure_group` body (rebuilds on caret blink re-apply disclosure padding). Wrap reactive disclosure contents in a plain `vstack` / `View` container.
6. **Persistent widget state (`StateStore` / `component_state()`):** Never hand-roll per-pane `HashMap` caches or fixed control arrays. Use `StateStore` with `store.scope(&selected_part_id)` in the inspector so switching parts cleanly resets edit drafts and popovers; use `SelectState` + `select_with_state(...)`.
7. **Single source of mutable settings:** Share one `Rc<RefCell<WorkbenchSettings>>` + `Signal<u64>` revision counter across workspace, status bar, and Preferences modal; persist window geometry and split-pane ratios with `View › Reset Panel Layout`.
8. **Modular app architecture (`< 1,000` lines/file):** Split `eutactic-app/src/` cleanly from day one: `main.rs`, `app.rs`, `theme.rs`, `icons.rs`, `workspace.rs`, `inspector.rs`, `drc_panel.rs`, `export_dialog.rs`, `renderer.rs`, `camera.rs`, `impostors.wgsl`, `platform_io.rs`, `worker.rs`.

---

## 4. Interaction Models, Save Semantics & Plain-Language Copy

1. **Discrete actions use `on_click`, never `on_pointer_down`.** Reserve `on_pointer_down` strictly for 3D viewport orbit/pan/box-drag initiation.
2. **Direct manipulation & the 1-to-99 test:** Every numeric parameter (bearing radius, tube length, chiral `(n, m)`, clearance target, cutaway plane offset, mate angle) uses `NumberInput` (editable text field with trailing chevron stepper and auto-inferred precision from `.step(...)`), sized to its data class rather than stretched `100%`. Pair with a slider only for continuous spatial scrubbing (cutaway depth, mate rotation/translation).
3. **Toolbar/status-bar selects:** Always call `.in_toolbar()` or `.in_status_bar()` on `Select` widgets placed inside bars.
4. **Save models — never mix:**
   - *Immediate apply (Model A):* Theme light/dark, length unit (`nm` / `Å`), viewport lens, cutaway planes, camera projection.
   - *Explicit Save/Cancel with snapshot (Model B):* `Export to LAMMPS…` dialog, `Preferences` dialog, custom unit-cell editor — all built with `dialog_shell(title, body)`, `.dismiss_on_outside(false)` on multi-field forms, `.on_cancel(...)` reverting previewed state, and app-global shortcuts gated while a modal is open.
5. **No non-functional UI:** Never render disabled buttons, grayed-out tabs, or placeholder sliders for unimplemented M2–M5 features. Keep future milestones in `docs/ROADMAP.md` and code comments only.
6. **Plain-language copy gate:** Never leak Rust identifiers, enum variant names, snake_case field names, `{e:?}` debug output, or literal Markdown backticks into user-facing UI text:
   - Good: `"Inter-part clash (0.21 nm)"`, `"Unsatisfied valence (1 dangling bond)"`, `"Diamond (100) 2×1 dimer rows"`, `"Export to LAMMPS…"`, `"Follow OS"`, `"Nanometers (nm)"`.
   - Bad: `"InterPartHardClash"`, `"DanglingValence"`, `"PassivationMode::VirtualCarbon"`, `"dimer_100_2x1"`, `".lmp"`.
7. **Accessibility:** Every custom interactive row/card uses `interactive_surface(...)` with explicit `Role`, spoken `label(...)`, and state (`a11y_selected`, `a11y_expanded`, `a11y_value`, `a11y_number`). Keyboard order flows cleanly: toolbar → assembly tree → 3D viewport → inspector → DRC drawer, with Up/Down list navigation in the part tree and DRC table.

---

## 5. `wasm32` / WebGPU Rules (Baked In From Day 1)

- Use `web_time::Instant` everywhere — never `std::time::Instant`.
- Use `lumina-engine` with `webgpu` (never `webgl`), and validate all WGSL shaders with `naga` unit tests enforcing uniform control flow for any `textureSample`.
- Gate `rfd` native file dialogs, filesystem paths, `std::process::exit`, and `std::thread` behind `#[cfg(not(target_arch = "wasm32"))]`, providing `web-sys` Blob download / file-input fallbacks on web.

---

## 6. Verification Gates for Every UI Change

1. **Headless layout tests (`lumina-ui/headless`):** Every panel, drawer, and modal has a `ViewTree::compute_layout` test exercising **populated/stressed states** (active DRC errors + warnings + expanded drawer + cutaway controls + open Export dialog) asserting non-collapsed `1px` dividers (`height >= 1.0`), non-overlapping header/scroller/footer rects, and minimum usable scrollable viewport height.
2. **Live MCP visual verification (`--features devtools`):** Before declaring any UI milestone done, launch `eutactic-app` via `lumina` MCP, inspect `list_elements` and screenshots of every touched surface (main viewport, inspector, DRC drawer with populated findings, Export modal, light + dark themes, and focused text/number input states), plus a `--release --features devtools` frame-timing smoke check (`layout:*` `< 1 ms` p50 at idle, zero `> 16.67 ms` spikes).

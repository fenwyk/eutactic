# Declarative Assembly Recipes (`.eutactic.toml` / `.eutactic.json`)

`eutactic` lets you author arbitrary multi-part crystal + chiral CNT + analytic CSG + heteroatomic substitution + passivation + kinematic mate assemblies in clean, git-diffable TOML or JSON files — with **live file-watch hot reload** in `eutactic-app` and full CLI/CI parity across `build`, `drc`, `dfm`, `relax`, `md`, `stiffness`, `pmf`, `calibrate-steric`, `reactive-subbox`, `export-lammps`, `export-gromacs`, `export-psf`, and `export-xyz`.

---

## Quick Start

```bash
# Generate a commented starter recipe (bearing | flexure | workpiece)
cargo run --release -p eutactic-cad --bin eutactic -- \
  init-recipe --template bearing --out ./my_bearing.eutactic.toml

# Validate schema, expressions, and Atomic DRC (supports --set parameter sweeps)
cargo run --release -p eutactic-cad --bin eutactic -- \
  validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=42.0

# Run any downstream analysis or export directly against your recipe
cargo run --release -p eutactic-cad --bin eutactic -- \
  dfm --recipe ./my_bearing.eutactic.toml --tooltip dcb6ge --mode layer-z
cargo run --release -p eutactic-cad --bin eutactic -- \
  export-lammps --recipe ./my_bearing.eutactic.toml --potential bonded --out ./deck

# Open in eutactic-app with automatic live reload on save
cargo run --release -p eutactic-app -- --recipe ./my_bearing.eutactic.toml
```

Ready-to-edit examples live in `examples/recipes/`:
- `examples/recipes/sleeve_bearing.eutactic.toml` — Parametric diamondoid housing + concentric `(10,10)` CNT shaft + revolute mate.
- `examples/recipes/sic_flexure.eutactic.toml` — Monolithic diamondoid flexure with Si-doped mid-span, pinned anchor, fluorinated end tab, and zero-magic-number auto-calibrated `[machine]` compliance (`ORB3-D3 Δ-NN`).
- `examples/recipes/diamond_111_workpiece.eutactic.toml` — `(111)`-oriented diamond substrate with pinned base and central bare `ACTIVE_SITE` radical patch.
- `examples/recipes/planetary_gearbox.eutactic.toml` — Interlocking 8-tooth diamondoid spur gear pair mounted on a stationary thrust-capped dual-axle stator frame, driving `-1:1` (`±1.02°` backlash, zero tooth slip) purely under `AtomicContact` and `Free 6-DOF` BAOAB dynamics.
- `examples/recipes/orthogonal_gears.eutactic.toml` — 90° orthogonal FIRE-relaxed exact `C_8` spoked diamondoid ring gears (`kind = "spoked_ring_gear"`) on `(12,12)` CNT axles covalently welded (`weld_to`) to symmetric dual-sided `(111)` thrust caps overhanging the bore 360°, supporting `1-DOF`, `Free 6-DOF`, `Modal`, and full-atomistic tooth-contact MD (`eutactic md --recipe examples/recipes/orthogonal_gears.eutactic.toml --drive-mates`).
- `examples/recipes/molecular_pump.eutactic.toml` — 3-part concentric `(17,17)/(12,12)` CNT piston compressor (`3,581` atoms, `3.39 Å` graphite-spacing seal, zero blow-by) with an integrated 3-pillar overhead atomic lift-limiter cage packing `64` explicit Neon (`Ne`) molecules (`[[machine.fluid_zones]]`) that compress to `417.3 MPa`, lift an un-driven passive Si-doped check-valve `+2.94 Å` without bore plunge, and eject out the exhaust port (`3,000 mol/ns`).
- `examples/recipes/co2_cam_filter.eutactic.toml` — 3-part monolithic-housing rotating-swashplate desmodromic CO₂ capture filter (`10,202` atoms, `0` DRC errors) with ZERO floating parts, ZERO `parent` links, and ZERO phantom return springs: a thrust-retained `20°`-tilted swashplate drives a two-sided C-yoke compression piston on both upstroke and downstroke over `16 CO₂ + 16 H₂` syngas (`51.3 MPa`, `0` blow-by), trapping `100%` of quadrupolar `CO₂` while passing purified `H₂` through three `3.70 Å` polar fluorinated molecular-sieve pores (`9.79e-6` First-Law residual).

---

## Schema Reference (`schema_version = 1`)

### 1. Parameters (`[params.<name>]`), Derived `[locals]`, & Expressions

Every numeric geometry, transform, CNT, or mate field accepts either a bare number (`21.0`) or a deterministic formula string referencing `[params.*]` and `[locals.*]`:

- **Operators:** `+`, `-`, `*`, `/`, `%` (modulo), unary `-`, parentheses `(...)`
- **Functions:** `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `abs(x)`, `sqrt(x)`, `pow(a, b)`, `sin(x)`, `cos(x)`, `tan(x)`, `atan2(y, x)`, `sin_deg(x)`, `cos_deg(x)`, `floor(x)`, `ceil(x)`, `round(x)`
- **Constants:** `pi`, `tau`

Derived `[locals]` formulas are evaluated in dependency order before building parts or mates (so locals may reference both `[params.*]` and other `[locals.*]`):

```toml
[locals]
half_len = "housing_length * 0.5"
outer_wall = "bore_radius + 6.5"
```

Any parameter declared under `[params.<name>]` is automatically rendered as a live `NumberInput` stepper inside `eutactic-app`'s Inspector and can be overridden on the CLI via `--set <name>=<value>`.

```toml
[params.outer_radius]
value = 21.0
min = 16.0
max = 30.0
step = 0.5
unit = "Å"
label = "Outer radius"
```

### 2. Parts (`[[parts]]`)

Each part declares `id` (unique slug referenced by mates), `name` (plain-language UI title), optional `visible` / `frozen`, and one of `kind = "crystal"`, `kind = "cnt"`, or `kind = "import"`:

- **Crystal motifs (`motif.type`):**
  - `cubic_diamond` (optional `a`, default `3.567 Å`)
  - `silicon` (optional `a`, default `5.431 Å`)
  - `sic_3c` (optional `a`, default `4.3596 Å`)
  - `lonsdaleite` (hexagonal diamond)
  - `germanium` (optional `a`, default `5.658 Å`)
  - `hexagonal_bn` (layered `h-BN`, `P6₃/mmc`, `sp²`)
  - `graphite` (Bernal `AB` graphite, `P6₃/mmc`, `sp²`)
  - `sic_2h` (wurtzite `2H-SiC`, `P6₃mc`)
  - `alpha_quartz` (`α-SiO₂`, trigonal `P3₁21`)
  - `black_phosphorus` (orthorhombic `Cmce` puckered sheets)
  - `cif` (`path` relative to the recipe file, optional `name` — expands space-group symmetry operations and infers `sp²`/`sp³` hybridization automatically)
  - `custom` (`name`, `abc = [a, b, c]`, optional `angles_deg = [α, β, γ]`, `sites = [{ element, frac, hybridization }]`)
- **Crystal placement & orientation:** `align_miller_to_z = [h, k, l]` (e.g. `[1, 1, 1]` for `(111)` surfaces), `rotation_deg = [rx, ry, rz]`, and `translation = [x, y, z]` move the entire crystal part (lattice, local `volume`, `substitutions`, `freeze_regions`, `active_site_regions`, and `passivation.regions`) uniformly in world space—identical to `kind = "cnt"` and `kind = "import"`. Use `lattice_offset = [dx, dy, dz]` when you want to shift only the crystal lattice phase inside a fixed volume.
- **Analytic CSG volumes (`op`):**
  - `aabb { min, max }`
  - `sphere { center, radius }`
  - `cylinder { center, axis, radius, half_length }`
  - `tube { center, axis, inner_radius, outer_radius, half_length }`
  - `cone { center, axis, base_radius, top_radius, half_length }`
  - `half_space { normal, offset }`
  - `miller_half_space { miller = [h, k, l], offset_d }` (cuts along crystal interplanar `d`-spacings)
  - `union { items = [...] }`, `smooth_union { k, items = [...] }` (polynomial fillet blend), `intersect { items = [...] }`, `subtract { base, cut }`
  - `transform { inner, translation, rotation_deg }`
- **Chiral nanotubes (`kind = "cnt"`):** either explicit `n`, `m`, `length` OR concentric auto-selection via `around_radius` + optional `target_clearance` (default `3.4 Å`), plus optional `bond_length` (default `1.42 Å`), `element` (default `"C"`), `translation`, `rotation_deg`.
- **Exact `C_N` spoked diamondoid ring gears (`kind = "spoked_ring_gear"`):** constructs one periodic cylindrical-mapped diamond sector (inner bearing collar + narrow radial spokes + thin curved circular outer hoop + rounded tapered radial finger teeth with smooth covalent root fillets), tiles it `tooth_count`× around `+Z`, passivates symmetrically, and FIRE-relaxes to equilibrium (`tooth_count`, `face_width`, `bore_radius`, `collar_outer_radius`, `hoop_inner_radius`, `hoop_outer_radius`, `tip_radius`, optional `tooth_half_width`, `spoke_half_width`, `relax_steps`, `rotation_deg`, `translation`).
- **Imported structures (`kind = "import"`):** `path` (resolved relative to the recipe file; supports `.xyz`/`.extxyz`, `.pdb`/`.ent`, `.mmp`, `.data`, `.cif`/`.mcif`, `.gro`, `.mol`/`.sdf`, and `.mol2`), optional `inline_content` (embedded structure file text allowing portable and browser `wasm32` recipes to build without disk access), optional `format`, `center_at_origin = true|false`, `split_parts = true|false` (preserve multi-chain/multi-component subassemblies), `rotation_deg`, and `translation`. Imported parts skip auto-passivation unless `[parts.passivation]` is explicitly supplied.
- **Pattern repetition (`[parts.repeat]`):**
  - `kind = "polar"`: `{ count, axis, center?, step_deg?, separate_parts? }`
  - `kind = "linear"`: `{ count, step, separate_parts? }`
- **Covalent part welding (`weld_to = "<part_id>"`):** covalently grafts a `kind = "cnt"` or `kind = "crystal"` part directly onto a host part under one shared `part_id` before passivation—automatically inferring cross-interface covalent bonds (such as `C(sp²)–C(sp³)` CNT-to-diamond heterojunctions) with zero air gap.
- **Heteroatomic substitutions (`[[parts.substitutions]]`):** `{ volume, from?, to, only_bond_count? }` applied prior to passivation so valence and passivants adapt automatically.
- **Boundary & active-site regions:** `freeze_elements = ["C"]` (optional part-level element filter when `frozen = true`—for example locking only the carbon skeleton while keeping surface hydrogens thermally mobile in full-atom MD), `[[parts.freeze_regions]]` (`AtomFlags::FROZEN`, accepting an optional `elements = ["C", ...]` filter alongside any analytic volume), and `[[parts.active_site_regions]]` (`AtomFlags::ACTIVE_SITE`).
- **Passivation (`[parts.passivation]`):** `default = "hydrogen" | "fluorine" | "chlorine" | "bare"`, `reconstruct_100_dimers`, `concave_policy = "fill_carbon" | "fill_oxygen" | "fill_nitrogen" | "flag_only"`, and ordered `[[parts.passivation.regions]]` overrides.

### 3. Kinematic Mates (`[[mates]]`) & Coupled Gear Ratios

- `fixed { id?, name, part }`
- `revolute { id?, name, part, axis_origin, axis_dir, angle_deg?, min_deg, max_deg, coupled_to?, ratio? }`
- `prismatic { id?, name, part, axis_dir, offset_angstrom?, min_angstrom, max_angstrom, coupled_to?, ratio? }`
- `helical { id?, name, part, axis_origin, axis_dir, pitch_angstrom, turns?, min_turns, max_turns, coupled_to?, ratio? }`

When `coupled_to` references another mate's `id` or `name`, scrubbing or posing the driving mate automatically drives the follower mate at `ratio * driver_value` in lockstep.

### 4. Multibody Machine Co-Simulation (`[machine]`, `[[machine.joints]]`, `[[machine.drives]]`, `[[machine.fluid_zones]]`)

Optionally declare live coupled BAOAB multibody dynamics directly in a recipe (see `examples/recipes/planetary_gearbox.eutactic.toml`, `examples/recipes/orthogonal_gears.eutactic.toml`, and `examples/recipes/molecular_pump.eutactic.toml`) to drive the assembly under real `AtomicContact` (`AIREBO` / `ORB3-D3` Δ-NN) in `eutactic machine --recipe <file>` or the workbench **Machine Sim** drawer at `>= 60 fps` via zero-copy per-part GPU `Mat4` transforms:

- **`[machine]`:**
  - `temperature_k` (default `300.0`; `0.0` for pure conservative NVE)
  - `dt_fs` (default `20.0`; automatically sub-stepped to `≤ 7.5 fs` for `1-DOF`, `≤ 5.0 fs` for `Free 6-DOF`, `≤ 3.0 fs` for `Modal`, and `≤ 2.0 / 1.25 fs` for monatomic / polyatomic working fluids)
  - `modal_elastic_parts = ["part_id_a", ...]` (optional list of deformable parts to equip with Craig–Bampton covalent elastic bending modes)
- **`[[machine.joints]]` (`kind`):**
  - `revolute_bearing { id, name, part, parent?, axis_origin, axis_dir, pmf_amplitude_mev?, pmf_harmonics?, radial_stiffness_npm?, drag_coeff_nms_rad? }`
  - `prismatic_slide { id, name, part, parent?, axis_dir, pmf_amplitude_mev?, pmf_period_a?, lateral_stiffness_npm?, drag_coeff_ns_m? }`
  - `helical_screw { id, name, part, parent?, axis_origin, axis_dir, pitch_a_per_rev, pmf_amplitude_mev?, pmf_harmonics?, drag_coeff_nms_rad? }`
  - `free_rigid_body { id, name, part, drive_axis_origin?, drive_axis_dir?, drag_lin_ns_m?, drag_rot_nms_rad? }` — full unconstrained 6-DOF rigid body (DLM quaternion BAOAB) held solely by atomic bearing/endcap contacts; you can also promote any 1-DOF recipe at runtime via `--free-6dof` or the **`Free 6-DOF`** toolbar toggle.
  - `gear_mesh { name, driving?, driven, carrier?, ratio, tooth_stiffness_nm_rad?, backlash_rad?, mesh_damping_nms_rad? }` — used only in `IdealizedKinematic` mode (`AtomicContact` resolves tooth-on-tooth contact directly from real surface atoms); omitting `backlash_rad` auto-derives the physical vdW flank-contact profile from atomic coordinates.
  - `compliant_flexure { id, name, part, parent?, axis_origin, axis_dir, is_rotational?, stiffness_si?, cubic_stiffness_si?, drag_coeff_si? }` — omitting `stiffness_si` (or passing `--calibrate-compliance` / clicking **Calibrate**) runs a 4-point symmetric FIRE probe under `AIREBO` / `ORB3-D3` Δ-NN to derive exact linear `k₂`, cubic `k₄`, and phonon drag with zero magic numbers.
  - `hard_stop { name, target, min_q, max_q, wall_stiffness_si }`
- **`[[machine.drives]]` (`kind`):**
  - `constant_torque { name, target, effort_si }`
  - `velocity_servo { name, target, target_vel_si, kp_si, max_effort_si }`
  - `harmonic_oscillator { name, target, amplitude_si, frequency_hz }`
- **`[[machine.fluid_zones]]` (Explicit 6-DOF Working Fluid & Feedstock Molecules):**
  Pack explicit rigid-body molecules into a cavity volume (`box` or `cylinder`) with 2-way Newton's 3rd Law coupling onto solid pistons, rotors, and passive check-valves:
  ```toml
  [[machine.fluid_zones]]
  name = "Compression Chamber (Ne)"
  species = "ne"                # ne | ar | h2 | n2 | o2 | co2 | ch4 | h2o | c2h2 | c2h4
  molecule_count = 64           # or omit / set 0 and pass target_pressure_mpa
  # target_pressure_mpa = 25.0
  shape = "cylinder"            # cylinder | box
  center = [0.0, 0.0, 0.5]      # for cylinder (box uses min = [...], max = [...])
  axis = [0.0, 0.0, 1.0]
  radius = 9.5
  half_length = 7.5
  temperature_k = 300.0
  port_origin = [0.0, 0.0, 13.5]       # optional exhaust port for mol/ns telemetry
  port_normal = [0.0, 0.0, 1.0]
  port_aperture_radius = 12.0
  ```

### 5. Default Hero Camera Framing (`[camera]`)

Optionally declare a default 3D viewport camera angle so opening the recipe (or pressing **`R`** to reset the view) frames a cutaway window or hero mechanism directly without manual orbiting:

```toml
[camera]
yaw_deg = -90.0    # 0° = +X, 90° = +Y, -90° = -Y front view
pitch_deg = 20.0   # elevation above XY plane (-87°..=87°)
# Optional overrides (when omitted, bounds auto-fit cleanly at any scale):
# distance = 92.0
# target = [0.0, 0.0, -4.0]
```

You can also orbit to your preferred angle in `eutactic-app` and click **Hero View** in the Inspector's **Declarative Recipe** card (or run **`Set Recipe Hero Camera View`** from `⌘K`) to write `[camera]` straight into the recipe.

---

## Embedded Recipe Editor & Live Reload in `eutactic-app`

You can author and iterate on `.eutactic.toml` recipes either directly inside `eutactic-app` or from an external editor:
- **Built-in Live Recipe Editor (`File → Live Recipe Editor`, `⇧⌘R`, or Inspector → Edit Source):** Opens the syntax-highlighted **Recipe Editor** drawer tab with starter templates (`Parametric Diamond/CNT Bearing`, `Heteroatomic Silicon-Carbon Flexure`, `Diamond (111) C₂ Deposition Workpiece`), inline parse diagnostics, **Open…** / **Save…** round-tripping, and **`⌘Enter` / Build & Load** to compile straight into the 3D viewport (works identically on desktop and in the WebGPU browser showcase via `?tour=recipe`).
- **External editor live reload:** When a `.eutactic.toml` or `.eutactic.json` file is opened from disk (via `--recipe` or the toolbar **Recipe…** button), `eutactic-app` polls its content fingerprint every `250 ms` (safe under atomic editor rename-saves):
  - Saving valid edits automatically rebuilds on the background worker while preserving your 3D camera orbit and updating Inspector parameters.
  - Saving mid-edit syntax or schema errors keeps the last valid 3D assembly on screen and displays an inline error banner in the Inspector until you save a valid file.
  - Editing `[params.*]` steppers in the Inspector updates the live model immediately; click **Save Recipe…** to write updated parameter values back to TOML/JSON.

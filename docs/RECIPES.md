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
- `examples/recipes/sic_flexure.eutactic.toml` — Monolithic diamondoid flexure with Si-doped mid-span, pinned anchor, and fluorinated end tab.
- `examples/recipes/diamond_111_workpiece.eutactic.toml` — `(111)`-oriented diamond substrate with pinned base and central bare `ACTIVE_SITE` radical patch.

---

## Schema Reference (`schema_version = 1`)

### 1. Parameters (`[params.<name>]`) & Expressions

Every numeric geometry, transform, CNT, or mate field accepts either a bare number (`21.0`) or a deterministic formula string referencing `[params.*]`:

- **Operators:** `+`, `-`, `*`, `/`, unary `-`, parentheses `(...)`
- **Functions:** `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `abs(x)`, `sqrt(x)`, `sin(x)`, `cos(x)`, `sin_deg(x)`, `cos_deg(x)`, `floor(x)`, `ceil(x)`
- **Constants:** `pi`, `tau`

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
  - `lonsdaleite`
  - `custom` (`name`, `abc = [a, b, c]`, optional `angles_deg`, `sites = [{ element, frac, hybridization }]`)
- **Crystal orientation:** `align_miller_to_z = [h, k, l]` (e.g. `[1, 1, 1]` for `(111)` surfaces), `rotation_deg = [rx, ry, rz]`, `translation = [x, y, z]`.
- **Analytic CSG volumes (`op`):**
  - `aabb { min, max }`
  - `sphere { center, radius }`
  - `cylinder { center, axis, radius, half_length }`
  - `tube { center, axis, inner_radius, outer_radius, half_length }`
  - `half_space { normal, offset }`
  - `union { items = [...] }`, `intersect { items = [...] }`, `subtract { base, cut }`
  - `transform { inner, translation, rotation_deg }`
- **Chiral nanotubes (`kind = "cnt"`):** `n`, `m`, `length`, optional `element` (default `"C"`), `translation`, `rotation_deg`.
- **Imported structures (`kind = "import"`):** `path` (resolved relative to the recipe file; supports `.xyz`/`.extxyz`, `.pdb`/`.ent`, NanoEngineer-1 `.mmp`, and LAMMPS `.data`), optional `format = "xyz" | "pdb" | "mmp" | "lammps"` (auto-detected if omitted), `center_at_origin = true|false`, `rotation_deg`, and `translation`. Imported parts skip auto-passivation unless `[parts.passivation]` is explicitly supplied.
- **Heteroatomic substitutions (`[[parts.substitutions]]`):** `{ volume, from?, to, only_bond_count? }` applied prior to passivation so valence and passivants adapt automatically.
- **Boundary & active-site regions:** `[[parts.freeze_regions]]` (`AtomFlags::FROZEN`) and `[[parts.active_site_regions]]` (`AtomFlags::ACTIVE_SITE`).
- **Passivation (`[parts.passivation]`):** `default = "hydrogen" | "fluorine" | "bare"`, `reconstruct_100_dimers`, `concave_policy = "fill_carbon" | "fill_oxygen" | "fill_nitrogen" | "flag_only"`, and ordered `[[parts.passivation.regions]]` overrides.

### 3. Kinematic Mates (`[[mates]]`)

- `fixed { name, part }`
- `revolute { name, part, axis_origin, axis_dir, angle_deg?, min_deg, max_deg }`
- `prismatic { name, part, axis_dir, offset_angstrom?, min_angstrom, max_angstrom }`
- `helical { name, part, axis_origin, axis_dir, pitch_angstrom, turns?, min_turns, max_turns }`

---

## Live Reload Behavior in `eutactic-app`

When a `.eutactic.toml` or `.eutactic.json` file is open (via `--recipe` or the toolbar **Recipe…** button), `eutactic-app` polls its content fingerprint every `250 ms` (safe under atomic editor rename-saves):
- Saving valid edits automatically rebuilds on the background worker while preserving your 3D camera orbit and updating Inspector parameters.
- Saving mid-edit syntax or schema errors keeps the last valid 3D assembly on screen and displays an inline error banner in the Inspector until you save a valid file.
- Editing `[params.*]` steppers in the Inspector updates the live model immediately; click **Save Recipe…** to write updated parameter values back to TOML/JSON.

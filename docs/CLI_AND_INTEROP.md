# CLI Reference, Exports & Production Interop

`eutactic` ships a silent, scriptable headless CLI (`eutactic`) built on the exact same `eutactic-core` and `eutactic-phys` crates as the interactive desktop/WebGPU workbench—so every DRC check, machine simulation, compliance calibration, and export is reproducible in CI.

---

## Universal Input Flags

Nearly every `eutactic` subcommand accepts any of four geometry sources:

| Flag | Example | Description |
| :--- | :--- | :--- |
| `--preset <name>` | `--preset orthogonal-gears` | Any of the 14 built-in nanomechanical showcase presets (`eutactic list-presets`) |
| `--recipe <file>` | `--recipe examples/recipes/molecular_pump.eutactic.toml` | Declarative `.eutactic.toml` / `.eutactic.json` recipe (supports `--set key=val` overrides) |
| `--project <path>` | `--project ./my_design.eutactic` | Schema-v1 single-file `.eutactic` archive or git-diffable `.eutactic/` directory bundle |
| `--input <file>` | `--input ./bearing.mmp` | Direct external import (`.mmp`, `.pdb`, `.data`, `.xyz`/`.extxyz`, `.cif`, `.gro`, `.mol`/`.sdf`, `.mol2`) |

---

## Core Subcommands

### Design, Verification & Presets

```bash
# List all 14 built-in presets and audit every preset for 0 static & swept DRC errors
eutactic list-presets
eutactic audit-presets

# Run Atomic DRC (exits non-zero on hard errors) and 5-axis Atomic DFM reachability
eutactic drc --recipe ./my_bearing.eutactic.toml
eutactic dfm --preset heteroatomic-bearing --tooltip dcb6ge --mode layer-z

# Generate a starter recipe or validate parameter sweeps in CI
eutactic init-recipe --template bearing --out ./my_bearing.eutactic.toml
eutactic validate-recipe --recipe ./my_bearing.eutactic.toml --set housing_length=42.0

# Inspect or pack/unpack .eutactic project bundles (single-file <-> git-diffable directory)
eutactic project info --in ./my_design.eutactic
eutactic project unpack --in ./my_design.eutactic --out ./my_design_dir.eutactic
eutactic project pack --in ./my_design_dir.eutactic --out ./my_design.eutactic
```

### Real-Time Atomistic Machine Simulation (`eutactic machine`)

Defaults to **`Atomic Contact`** with auto-selected **`AIREBO C/H`** or **`ORB3-D3 Hetero-8`** Δ-NN pair LUTs:

```bash
# 90° orthogonal gears in unconstrained Free 6-DOF + Craig-Bampton covalent modal elasticity
eutactic machine --preset orthogonal-gears --free-6dof --modal-elastic --steps 2000

# Auto-calibrate SiC flexure compliance via 4-point ORB3-D3 FIRE probe (zero magic numbers)
eutactic machine --recipe examples/recipes/sic_flexure.eutactic.toml --calibrate-compliance --steps 2000

# Explicit 6-DOF working fluid pump & passive check-valve (64 Ne molecules)
eutactic machine --recipe examples/recipes/molecular_pump.eutactic.toml --steps 3000

# Full-scale 111k-atom planetary reducer with swept motion-envelope DRC
eutactic machine --preset planetary-reducer --full-scale --steps 4000 --check-envelope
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

# Full-atomistic driven tooth-contact MD on 90° orthogonal gears
eutactic md --preset orthogonal-gears --drive-mates --steps 3000 --damp 0 --out ./ortho_md.xyz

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

# Third-Party Notices & Scientific Provenance

`eutactic` itself (all Rust source code, WGSL shaders, declarative recipes, training scripts, and the bundled `training/models/twoscale_airebo_ch_v1.json` and `training/models/twoscale_orb3_d3_hetero8_v1.edelta` neural Δ-potential weights) is dual-licensed under the **MIT License** or **Apache License, Version 2.0**, at your option.

This file documents third-party creative attributions and scientific provenance for components referenced or adapted in `eutactic`.

---

## 1. UI Vector Iconography (ISC License)

Several `24×24` stroked vector icon paths in `crates/eutactic-app/src/icons.rs` follow the visual geometry and conventions of **Lucide Icons**, which is distributed under the ISC License:

> ISC License
>
> Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.
>
> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

## 2. Force-Field Baseline & Neural Δ-Potential Provenance

`eutactic` is a clean-room implementation and **does not include, copy, link, or redistribute** source code or parameter tables from LAMMPS, NanoEngineer-1, NanoDynamics-2, or other GPL-licensed molecular mechanics software.

- **Classical UFF/MM3-Class Baseline (`eutactic-phys/src/forcefield.rs`):**
  Uses standard published covalent radii, bond-order rules, and harmonic/cosine-angle/shifted-force Lennard-Jones functional forms from the open scientific literature:
  - A. K. Rappé, C. J. Casewit, K. S. Colwell, W. A. Goddard III, and W. M. Skiff, *"UFF, a Full Periodic Table Force Field for Molecular Mechanics and Molecular Dynamics Simulations,"* J. Am. Chem. Soc. **114**, 10024–10035 (1992).
- **Bundled Two-Scale Δ-Potential (`training/models/twoscale_airebo_ch_v1.json`):**
  Trained from scratch by `eutactic`'s own MIT/Apache-2.0 MLX scripts (`training/train_two_scale_delta.py`) on numerical energy and force residuals `(E_teacher - E_UFF, F_teacher - F_UFF)` evaluated over synthetically generated diamondoid and carbon-nanotube geometries. The `v1` C/H teacher labels were computed locally using an external LAMMPS installation running the published AIREBO potential:
  - S. J. Stuart, A. B. Tutein, and J. A. Harrison, *"A reactive potential for hydrocarbons with intermolecular interactions,"* J. Chem. Phys. **112**, 6472–6486 (2000).
  - No LAMMPS source code or `CH.airebo` parameter files are distributed in this repository.
- **Bundled 8-Element DFT-Class Two-Scale Δ-Potential (`training/models/twoscale_orb3_d3_hetero8_v1.edelta`):**
  Trained from scratch by `eutactic`'s own MIT/Apache-2.0 PyTorch/CUDA scripts (`training/label_orb3_d3.py`, `training/train_two_scale_cuda.py`) on numerical energy and force residuals `(E_teacher - E_UFF, F_teacher - F_UFF)` across 8 nanomechanics elements (`C, H, Si, Ge, N, O, F, S`). Teacher labels were generated locally using:
  - **`orb-v3-conservative-inf-omat`** (Orbital Materials, **Apache-2.0**, trained on Meta FAIR's **OMat24** dataset distributed under **CC-BY-4.0**), plus
  - **Analytical PBE-D3(BJ) dispersion** via `AlchemiDFTD3` / `nvalchemiops` (**Apache-2.0**).
  - No ORB-v3 checkpoint weights or OMat24 structures are redistributed in this repository.
- **File Format Interoperability (`eutactic-core/src/import.rs`, `eutactic-phys/src/{lammps,extxyz,trajectory}.rs`):**
  Clean-room parsers and exporters for open community coordinate formats (Extended XYZ, PDB, NanoEngineer-1 `.mmp`, and LAMMPS data/dump text formats).

---

## 3. Rust Crate Dependencies

All direct and transitive Rust crate dependencies are verified automatically on every commit via `cargo-deny` (`deny.toml`) to ensure compatibility with `MIT OR Apache-2.0` (permissive licenses plus unmodified file-level `MPL-2.0` `option-ext` via `dirs`/`tray-icon`; zero GPL/AGPL-only crates).

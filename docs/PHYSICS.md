# Real-Time Atomistic Physics & Trust Contract

`eutactic` is engineered so you can design, iterate, and debug arbitrary diamondoid nanomachines—gears, planetary reducers, bearings, flexures, escapements, cams, and molecular fluid pumps—at **60 fps directly inside the CAD viewport**, while maintaining quantitative parity with full-atomistic MD (`LAMMPS CH.airebo`, `ORB-v3 + PBE-D3`, and `SAMSON`).

No calibrated magic numbers. No invisible analytical springs pretending teeth are touching across empty air. Every force in the interactive simulator traces back to real atomic coordinates and primary force-field / DFT ground truth.

---

## The Trust Contract (Fidelity Ladder)

**`Atomic Contact` is the default** across the `Simulate` workbench, the `eutactic machine` CLI, and CI verification gates. Every live run surfaces an explicit **fidelity tier badge** so you always know what physical effects are modeled:

| Fidelity Tier Badge | What Is Modeled | Typical Speed (`10k–25k` atoms) | When to Use |
| :--- | :--- | ---: | :--- |
| **`Idealized Kinematic`** *(amber)* | Analytical `GearMesh` springs & `HardStop` walls | `< 5 µs/step` (`120 fps`) | Early kinematic layout checks before finalizing tooth/bearing clearances |
| **`Atomic Contact (1-DOF · Δ-NN)`** | Real surface-atom `AIREBO` / `ORB3-D3` Δ-NN pair LUTs + Wolf/DSF electrostatics + dual-shell r-RESPA along authored joint axes | `75–155 µs/step` (`60 fps`) | Default high-speed design iteration for gears, bearings, screws, and planetary reducers |
| **`Atomic Contact (Free 6-DOF · Δ-NN)`** | Unconstrained 6-DOF rigid bodies (DLM quaternion BAOAB) held **only** by real atomic bearing/endcap contacts — zero mathematical rails | `68 µs/micro-step` (`60 fps`) | Auditing radial runout, shaft tilt, endcap axial retention, and bearing jamming |
| **`Atomic Contact (6-DOF + Modal · Δ-NN)`** | Unconstrained 6-DOF + Craig–Bampton covalent elastic bending modes (`u₁…uₖ`) + FIRE auto-calibrated flexure stiffness | `89 µs/micro-step` (`60 fps`) | Slender gear teeth, compliant flexures, living hinges, and elastic impact deflection |
| **`Atomic Contact (1-DOF/6-DOF + Fluid · Δ-NN)`** | Coupled explicit 3/5/6-DOF working-fluid & feedstock molecules (`Ne`, `Ar`, `H₂`, `CH₄`, `H₂O`, `C₂H₂`, `C₂H₄`) with 2-way Newton's 3rd Law wrenches | `~212 µs/micro-step` (`60–69 fps`) | Molecular piston/helical pumps, passive check-valves, and gas-tight seal verification |
| **`Full-Atom GPU MD`** | Unconstrained per-atom WGSL Metal/WebGPU Langevin/NVE MD with active drives (`Atom MD`, opening `Trajectory` playback & dynamic bond checks; up to `150k` atoms) | Seconds for `3.2 ps` driven (`10–30 ps` CLI) | Full-atom thermal & bond-integrity verification before exporting |
| **`LAMMPS / SAMSON Export`** | Full-topology `AIREBO`, `ReaxFF`, `MACE-MP`, or `.mol2` SAMSON handoff + `Compare Relaxed Structure…` round-trip | Batch / cluster | Final publication & synthesis sign-off |

---

## Phase 1 — Pre-Tabulated `AIREBO` / `ORB3-D3` Δ-NN Pair LUTs, Wolf/DSF & r-RESPA

Classical `UFF` Lennard-Jones predicts hydrogen–hydrogen steric walls ~`0.15–0.25 Å` too puffy relative to `AIREBO` and omits polar electrostatics on fluorinated (`C–F`) or heteroatomic (`Si/O/N/S`) surfaces. `eutactic` solves this in `eutactic-phys/src/atomic_contact.rs` without giving up `60 fps` interactivity:

1. **Unified `r²`-Indexed Cubic-Hermite LUT (`PairForceTable`):**
   On engine init, `AtomicContactEngine` tabulates `256` knots of the exact $C^1$-continuous inter-part potential per unordered species pair `(e_a ≤ e_b)`:
   $$U_{ab}(r) = U_{\text{UFF-SF}}(r) + \Delta U_{\text{inter\_pair}}(r) + U_{\text{Wolf-DSF}}(r)$$
   - Pure hydrocarbon (`C/H`) assemblies auto-select the bundled **`AIREBO C/H`** `TwoScaleDeltaPotential` (`r_cut = 6.5 Å`).
   - Heteroatomic/fluorinated assemblies default in `AutoDelta` to `UFF` shifted-force LJ + deterministic Gasteiger–Marsili Wolf/DSF polar electrostatics (avoiding short-range RBF overfitting in the v1 linear `ORB3-D3` `inter_pair` table; explicit `Orb3D3HeteroDelta` and `CustomDelta` remain selectable, and the `ORB3-D3` `intra` ACE-MLP continues powering covalent FIRE/stiffness/MD).
   - Custom `.edelta` packs drop in automatically via `--delta-potential <file>` or **Load Weights…**.
   - Inner pair loops run with **zero `sqrt()` and zero divisions**, verified to `< 1e-6` analytical vs. central-difference gradient error across every species pair.
2. **Gasteiger–Marsili Charges & Fennell–Gezelter Wolf/DSF Electrostatics:**
   Deterministic 6-iteration topological electronegativity equalization (`compute_gasteiger_charges`) assigns strictly neutral partial charges to polar bonds (`C–F`, `Si–O`, `C–N`, `Si–N`) evaluated through $C^1$-smooth shifted-force Wolf/DSF electrostatics.
3. **Dual-Shell Symplectic r-RESPA, Analytical Stiff Operators & Continuous Kish Damping:**
   Potential energy splits smoothly across a $C^2$ quintic transition (`[3.2, 4.2] Å`) into `U_short(r)` (fast L1-resident Pauli contact substeps `≤ 7.5 fs`) and `U_long(r)` (16-byte cache-aligned parallel `rayon` dispersion/electrostatic macro-steps), rebuilding neighbor lists only when exact rigid-body chord displacement exceeds `r_skin` (`0.85 Å` short / `1.0 Å` long). All stiff/velocity-dependent operators (`O_bath`, closed-form saturated `O_servo`, analytical `IdealizedKinematic` `GearMesh` damping, and zero-overshoot macro collision damping normalized by the continuous Kish effective contact count $N_{\text{eff}} = (\sum w_i)^2 / \sum w_i^2$) are unconditionally stable with exact machine-precision $\Delta K$ heat/work accounting and run off the UI thread on a dedicated native simulation worker (`sim_worker.rs`) with live `ms/step · steps/s` HUD telemetry.

![Phase 1 Live AIREBO Δ-NN Atomic Contact on 90° Orthogonal Diamondoid Gears](assets/physics_phase1_airebo.jpg)

### Phase 1 Verified Ground-Truth Parity
- **`90°` Orthogonal Gears vs. live `lmp_serial CH.airebo`:** H–H flank contact distance matches within **`0.019 Å`** and backlash within **`0.043°`** (`< 1e-4` First-Law NVE conservation, `75–86 µs/step`).
- **`heteroatomic-bearing` PMF & 6-DOF smoothness:** Redesigned incommensurate `(15,15)` strained-shell journal + covalently welded `[111]` thrust collars achieves a superlubric **`2.31 meV`** `AutoDelta` (`UFF + Wolf/DSF`) PMF barrier with smooth 1-DOF (`±2%` ripple) and Free 6-DOF (`r = 23–115 pm`, `tilt = 1.4°`, `First Law 8.6e-6`) rotation, while explicit `Orb3D3HeteroDelta` matches `compute_mate_pmf_with_delta` to **`0.00%`**.
- **`23.9k`-atom Epicyclic Planetary Reducer:** `4.00:1` exact Willis ratio purely under `AtomicContact` at `130–155 µs/step` (locked `60 fps`).
- **Adversarial & Cross-Tier Verification Gates (`physics_gates.rs`, `cross_tier_parity.rs`):** Release throughput gate verifies `< 1,500 µs/step` 1-DOF (`960 µs/step` on Apple M4) and `< 2,500 µs/step` Free 6-DOF (`756 µs/step`) on a `2,816`-atom off-origin tight polar `C/N/O/S/H` bearing (`2,957` active repulsive pairs, `1st Law 4.4–4.7e-6`), `303 µs/step` on `10.3k`-atom atomic gears, `0.38 ms/step · 2,396 steps/s` live at locked `60 fps` on `large_bearing.pdb` (`2,808` atoms, `1,422` pairs), and `0.068–0.102 Å` equilibrium clearance / `13.1%` PMF cross-tier parity across diamondoid, heteroatomic, orthogonal-gear, and working-fluid archetypes.

---

## Phase 2 — Unconstrained 6-DOF Rigid-Body Dynamics (`Free 6-DOF`)

Single-DOF `RevoluteBearing` or `PrismaticSlide` joints pin parts to invisible mathematical rails, masking real mechanical failures like radial runout, shaft tilt, thrust-cap rubbing, or axial walk-off.

- **Principal-Axis Diagonalization (`PartInertia::principal_axes`):** Exact `3×3` symmetric Jacobi eigendecomposition (`< 1e-13` reconstruction error) extracts exact principal moments `(I₁, I₂, I₃)` and body frame $R_{\text{prin}}$ from the real atomic coordinates.
- **Symplectic DLM Quaternion BAOAB Integrator:** Each `MachineJointSpec::FreeRigidBody` carries full 6-DOF state $(\mathbf{x}, \mathbf{q}, \mathbf{p}, \mathbf{L}_b)$ integrated via the 5-step **Dullweber–Leimkuhler–McLachlan (DLM)** symmetric Euler-rotation splitting:
  $$\mathcal{R}_1\!\left(\frac{\Delta t}{4}\right)\mathcal{R}_2\!\left(\frac{\Delta t}{4}\right)\mathcal{R}_3\!\left(\frac{\Delta t}{2}\right)\mathcal{R}_2\!\left(\frac{\Delta t}{4}\right)\mathcal{R}_1\!\left(\frac{\Delta t}{4}\right)$$
  preserving $\|\mathbf{q}\| = 1$, $\|\mathbf{L}_b\|^2$, and rotational kinetic energy symplectically, paired with 6-DOF Ornstein–Uhlenbeck bath thermostating and pure-axis external drive torques (leaving all 5 off-axis DOFs completely unconstrained).
- **One-Click Promotion:** Click **`Free 6-DOF`** in `Machine Sim` (or pass `--free-6dof` to `eutactic machine`) to drop all analytical rails and `GearMesh`/`HardStop` constraints, immediately surfacing live per-body **radial runout (`pm`)**, **axial play (`±pm`)**, and **shaft tilt (`°`)**.

![Phase 2 Live Unconstrained Free 6-DOF on 90° Orthogonal Diamondoid Gears](assets/physics_phase2_free_6dof.jpg)

### Phase 2 Verification Gates
- **Asymmetric Rigid-Body NVE:** `< 1e-6` energy drift over `10,000` steps (`< 1e-12` world angular momentum drift) and exact `3 k_B T` equipartition at `300 K`.
- **Bearing-Only `90°` Orthogonal Gears:** Both spoked ring gears spin freely on their `(12,12)` CNT journal axles and flush `(111)` hexagonal endcaps with zero mathematical rails (`First Law = 2.6e-5` live @ `60 fps`, `68.5 µs` per `5 fs` micro-step).
- **Negative Endcap-Removal Proof:** Removing one front hexagonal endcap under an axial shock retains the capped gear at **`+4.5 Å`** while physically ejecting the uncapped gear **`+53.3 Å`** off its CNT axle.

---

## Phase 3 — Auto-Calibrated Deformable Compliance & Craig–Bampton Modal Elasticity

Rigid-body simulation cannot capture flexure spring stiffness without hand-typed guesses, nor elastic tooth bending under torque. Phase 3 eliminates hand-typed compliance constants and adds reduced-order covalent elasticity directly inside `AtomicContact`:

1. **Zero-Magic-Number Flexure Compliance Auto-Calibration (`probe_flexure_axis_compliance_with_delta`):**
   - Automatically partitions monolithic single-part flexures (anchor vs. tip handle using an Euler–Bernoulli Hermite + 2nd-order uniform-tension axial warm-start) and multi-part flexures.
   - Runs a 4-point symmetric (`±q₁, ±q₂`) constrained FIRE energy/force probe under `UFF` or bundled `AIREBO` / `ORB3-D3` Δ-NN to fit exact linear stiffness $k_2$, quartic anharmonic stiffening $k_4$, and phonon drag $c$.
   - Cached by `(geometry_rev, force_model_id)` and explicitly badged as **`Calibrated (AIREBO/ORB3-D3 Δ-NN)`** vs. **`Hand-Typed`** in `Machine Sim` and `eutactic machine --calibrate-compliance`.
2. **Craig–Bampton Covalent Modal Elasticity (`compute_part_elastic_modes_with_delta`):**
   - Extracts lowest-frequency mass-orthogonalized covalent bending modes via fast bonded-FIRE static compliance solves ($K_{\text{cov}}\,\mathbf{u} = \mathbf{F}_{\text{ext}}$) projected into exact `UFF` / `Δ-NN` reduced stiffness matrices and Jacobi eigendecomposition.
   - Symplectically coupled into `AtomicContactEngine` with deformed live atom positions $\mathbf{r}_i(q, u) = T(q)(\mathbf{r}_{i,0} + \sum_m u_m \boldsymbol{\phi}_{m,i})$, exact modal Verlet chord bounds, exact generalized modal force projection $Q_m = \sum_i (R^T \mathbf{F}_i)\cdot \boldsymbol{\phi}_{m,i}$, and exact trigonometric-harmonic modal drift inside BAOAB (`≤ 3.0 fs` micro-steps).

| Live `6-DOF + Modal` Covalent Tooth Flexure (`90°` Gears) | Zero-Magic-Number `ORB3-D3 Δ-NN` Flexure Calibration (`SiC Flexure`) |
| :---: | :---: |
| ![Phase 3 Live 6-DOF + Modal Elasticity on Orthogonal Gears](assets/physics_phase3_modal_6dof.jpg) | ![Phase 3 Live Auto-Calibrated ORB3-D3 Compliance on SiC Flexure](assets/physics_phase3_flexure_calibrated.jpg) |

### Phase 3 Verification Gates
- **`flexure_hinge` Calibration:** `k₂ = 114.56 N/m`, `k₄ = 1.16e22 N/m³` — **`0.99%`** mid-point parity vs. independent full-atomistic FIRE.
- **`examples/recipes/sic_flexure.eutactic.toml`:** Auto-calibrates `k₂ = 31.93 N/m` (`ORB3-D3 Δ-NN`) with **`1.06e-6`** First-Law residual (no hand-typed `stiffness_si` required).
- **Modal Orthogonal Gears:** **`3.33e-7`** NVE conservation (`26.7 pm` impact deflection), exact `½ k_B T` modal equipartition at `300 K`, **`1.28e-4`** (`1-DOF + Modal`) and **`1.69e-4`** (`6-DOF + Modal`) driven First-Law residuals at `~60 fps`.

---

## Phase 4 — Explicit 6-DOF Working Fluid & Feedstock Molecules

Fluidic nanomachines (piston compressors, helical molecular injectors, sorting rotors, and passive check-valves) need real molecular bombardment—not scripted pressure waveforms.

- **Symplectic `FluidEngine` (`eutactic-phys/src/fluid.rs`):**
  - Declarative `[[machine.fluid_zones]]` pack rigid 3-DOF (`Ne`, `Ar`), 5-DOF (`H₂`, `N₂`, `O₂`, quadrupolar TraPPE `CO₂`, `C₂H₂`), or 6-DOF (`CH₄`, polar TIP3P `H₂O`, `C₂H₄`) molecules into `box` or `cylinder` cavities at target count or pressure (`MPa`) with exact Maxwell–Boltzmann velocities—including overlap-free multi-species gas mixtures sharing one chamber volume without double-counting virial volume.
  - Evaluates molecule–molecule and molecule–solid-wall interactions via $C^1$-smooth shifted-force LJ (`r_cut = 6.5 Å`) + Wolf/DSF electrostatics against static and movable surface-atom grids, applying **exact Newton's 3rd Law reaction wrenches `(-F, -r × F)`** back onto pistons, valves, and rotors.
  - Computes live **Clausius internal & wall-virial pressure (`MPa`)** and signed **port-plane throughput (`mol/ns`)**, rendered at `60–69 fps` via a `< 10 µs` pre-allocated GPU tail buffer (`AtomicRenderer::patch_fluid_sites`) that remains visible inside **Slice housing only** cutaways.

![Phase 4 Live Cutaway Molecular Piston Pump & Passive Check-Valve](assets/physics_phase4_fluid_pump.jpg)

### Phase 4 Verification Gates
- **Standalone EOS & NVE Gate (`64` mol, `300 K` NVE, `10k` steps):**
  - `Ne`: **`3.86e-5`** NVE drift, `P_virial = 8.35 MPa` / `P_wall = 8.24 MPa` vs. `P_ideal = 8.09 MPa` (`3.2% / 1.8%`).
  - `CH₄`: **`7.31e-5`** NVE drift, `P_virial = P_wall = 8.60 MPa` vs. `P_ideal = 8.18 MPa` (`5.1%`, matching excluded-covolume compressibility `Z ≈ 1.05`).
  - `CO₂` / `N₂` / `O₂` (`48` mol, 5-DOF `300 K` NVE, `8k` steps): **`1.18e-5` / `9.51e-6` / `7.93e-6`** NVE drift, `2.3%` / `8.8%` / `1.2%` virial EOS parity (including explicit `CO₂` quadrupole electrostatics `+0.70 e / −0.35 e`).
- **End-to-End Sealed Tilted-Annular-Cam CO₂ Filter (`examples/recipes/co2_cam_filter.eutactic.toml`):**
  - `7,247`-atom 4-part diamondoid cam-and-follower separator (`0` DRC errors, `0.267 nm` clearance) with carbon-only freezing (`freeze_elements = ["C"]` keeping surface `H` thermally mobile in full-atom MD), a `14°` tilted fluorinated cam ring, a gas-tight sealed cylindrical compression barrel (`4.2 Å` C-to-C piston seal, `0` downward blow-by), and a `16 CO₂ + 16 N₂` explicit gas mixture: drives only the rotor barrel (`374.1°`), lifting the parented piston **`+8.38 Å`** purely via atomic cam contact to compress the sealed chamber to **`106.3 MPa`** and eject **`14` molecules** straight through the polar fluorinated throat (**`5.03e-7`** First-Law residual, flat `0°`-tilt negative control passes, `127–133 fps` live with `Slice housing only` cutaway + `Studio` PCF shadows).
- **End-to-End Molecular Pump (`examples/recipes/molecular_pump.eutactic.toml`):**
  - Drives **only** the diamondoid piston upward (`0` DRC errors, `0` piston blow-by leakage); chamber pressure spikes to **`292.0 MPa`**, physically blasting the un-driven passive Si-doped check-valve open **`+10.45 Å`** and ejecting **`43` `Ne` molecules (`3,583 mol/ns`)** with First-Law residual **`2.34e-4`** (`ORB3-D3 Δ-NN`, `69 fps` live).
  - **Negative Control (`0` molecules, identical piston drive):** Check-valve lift is **`0.0000 Å`**, proving 100% of valve actuation originates from explicit molecular impacts.

---

## Two-Scale Conservative Neural Δ-Solver (Full-Atom GPU MD & FIRE)

When you promote a mechanism from `AtomicContact` to full-atomistic **GPU FIRE (`F`)**, **300 K Langevin MD (`M` / `Atom MD`)**, **`6×6` Stiffness**, or **Kinematic PMF**, `eutactic` runs a pure-Rust + WebGPU **two-scale conservative neural Δ-potential**:

$$E_{\text{total}} = E_{\text{UFF}} + \Delta E_{\text{intra}}(\mathbf{r};\, \text{part}_i = \text{part}_j) + \Delta E_{\text{inter}}(\mathbf{r};\, \text{part}_i \neq \text{part}_j), \qquad \mathbf{F} = -\nabla E_{\text{total}}$$

- **Exact `0.000 meV` covalent leakage across sliding interfaces:** Intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2 Å`) corrects covalent bonding and strain strictly within each part, while the dedicated inter-part channel (`r_cut = 10.5 Å`) fits isolated `meV`-scale sliding barriers.
- **Zero Python / PyTorch / CUDA runtime dependencies:** Embedded directly in native and WebGPU builds (`40.4 KB` `C/H` `AIREBO` pack + `213.5 KB` `.edelta` 8-element `ORB-v3 + PBE-D3(BJ)` pack).

| Benchmark (vs. live LAMMPS `CH.airebo` / `ORB-v3 + PBE-D3(BJ)`) | Classical `UFF` | `eutactic` Two-Scale Δ-NN | Reference |
| :--- | ---: | ---: | ---: |
| Diamondoid sliding slabs PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `20.1 meV` | **`47.7 meV`** (`0.01 meV` RMSE) | `47.7 meV` (`AIREBO`) |
| Unseen coaxial CNT axial PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `4.7 meV` | **`14.0 meV`** (`0.01 meV` RMSE) | `14.0 meV` (`AIREBO`) |
| 8-elem DFT (`213.5 KB`) median `\|ΔF\|` on `sliding_slabs_ch` / `sliding_oh_sh` / `Si` / `Ge` | `1,209` / `1,218` / `507` / `969 meV/Å` | **`70` / `128` / `88` / `95 meV/Å`** (`5.8–17.3×`) | `ORB-v3 + PBE-D3(BJ)` |
| 8-elem DFT unseen `heldout_cyl_cnt` / 7-elem `heldout_hetero_bearing` median `\|ΔF\|` | `1,086` / `1,261 meV/Å` | **`187` / `637 meV/Å`** (`5.8×` / `2.0×`) | `ORB-v3 + PBE-D3(BJ)` |
| Single-threaded CPU `f64` inference throughput (`C/H` / 8-elem DFT) | — | **`9.61` / `15.30 µs/atom`** (`104` / `65 atoms/ms`) | — |
| WGSL WebGPU compute parity vs. `f64` CPU oracle (`C/H` M4 / 8-elem RTX 5090) | — | **`5.74e-6` / `4.61e-6 eV/Å`** | — |

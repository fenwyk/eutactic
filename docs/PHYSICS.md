# Real-Time Atomistic Physics & Trust Contract

`eutactic` is engineered so you can design, iterate, and debug arbitrary diamondoid nanomachines—gears, planetary reducers, bearings, flexures, escapements, cams, and molecular fluid pumps—at **60 fps directly inside the CAD viewport**, while maintaining quantitative parity with full-atomistic MD (`LAMMPS CH.airebo`, `ORB-v3 + PBE-D3`, and `SAMSON`).

No calibrated magic numbers. No invisible analytical springs pretending teeth are touching across empty air. Every force in the interactive simulator traces back to real atomic coordinates and primary force-field / DFT ground truth. For the full reproducible head-to-head comparison against `LAMMPS CH.airebo`, `ORB-v3 + PBE-D3(BJ)`, `UMA`, and `SAMSON Web`, see **[`BENCHMARKS.md`](BENCHMARKS.md)**.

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
   - Heteroatomic/fluorinated assemblies (`C, H, Si, Ge, N, O, F, S, Cl`) auto-select the bundled **`ORB3-D3 Hetero-9 v2`** `TwoScaleDeltaPotential` (`278.2 KB` `.edelta`, `r_cut = 6.5 Å` single-well monotonic `inter_pair` with crisp Pauli walls and polarizability-scaled D3(BJ) wells), while `UffWolf` (`UFF` shifted-force LJ + deterministic Gasteiger–Marsili Wolf/DSF polar electrostatics) remains selectable and acts as the fallback for `P, Al, B`.
   - Custom `.edelta` packs drop in automatically via `--delta-potential <file>` or **Load Weights…**.
   - Inner pair loops run with **zero `sqrt()` and zero divisions**, verified to `< 1e-6` analytical vs. central-difference gradient error across every species pair.
2. **Gasteiger–Marsili Charges & Fennell–Gezelter Wolf/DSF Electrostatics:**
   Deterministic 6-iteration topological electronegativity equalization (`compute_gasteiger_charges`) assigns strictly neutral partial charges to polar bonds (`C–F`, `Si–O`, `C–N`, `Si–N`) evaluated through $C^1$-smooth shifted-force Wolf/DSF electrostatics.
3. **Dual-Shell Symplectic r-RESPA, Analytical Stiff Operators & Continuous Kish Damping:**
   Potential energy splits smoothly across a $C^2$ quintic transition (`[3.2, 4.2] Å`) into `U_short(r)` (fast L1-resident Pauli contact substeps `≤ 7.5 fs`, capped to `≤ 2.5 fs` on near-overlap `< 2.25 Å` and `≤ 1.0 fs` on severe overlap `< 1.60 Å`) and `U_long(r)` (16-byte cache-aligned parallel `rayon` dispersion/electrostatic macro-steps), rebuilding neighbor lists only when exact rigid-body chord displacement exceeds `r_skin` (`0.85 Å` short / `1.0 Å` long). Below the per-pair `25 eV/Å` (`≈ 40 nN/pair`, >6× covalent `C–C` bond rupture) repulsive onset, `PairForceTable` transitions via an exact $C^1$ linear-in-$r^2$ soft core so deeply interpenetrating edits seize cleanly against the Pauli wall instead of triggering explicit $1/r^{12}$ Verlet blowups, backed by a First-Law drift circuit breaker (`> 35%` with `K > 500 eV`). All stiff/velocity-dependent operators (`O_bath`, closed-form saturated `O_servo`, analytical `IdealizedKinematic` `GearMesh` damping, and zero-overshoot macro collision damping normalized by the continuous Kish effective contact count $N_{\text{eff}} = (\sum w_i)^2 / \sum w_i^2$) are unconditionally stable with exact machine-precision $\Delta K$ heat/work accounting and run off the UI thread on a dedicated native simulation worker (`sim_worker.rs`) with live `ms/step · steps/s` HUD telemetry.

![Phase 1 Live AIREBO Δ-NN Atomic Contact on 90° Orthogonal Diamondoid Gears](assets/physics_phase1_airebo.jpg)

### Phase 1 Verified Ground-Truth Parity
- **`90°` Orthogonal Gears vs. live `lmp_serial CH.airebo`:** H–H flank contact distance matches within **`0.019 Å`** and backlash within **`0.043°`** (`< 1e-4` First-Law NVE conservation, `75–86 µs/step`).
- **`heteroatomic-bearing` PMF & 6-DOF smoothness:** Redesigned incommensurate `(15,15)` strained-shell journal + covalently welded `[111]` thrust collars achieves a superlubric **`4.40 meV`** `AutoDelta` (`ORB3-D3 Hetero-9 v2`) PMF barrier (**`0.76%`** match to `compute_mate_pmf_with_delta` `4.43 meV`, and **`2.31 meV`** under `UffWolf`) with smooth 1-DOF (`1×` & `0.5×`) and Free 6-DOF rotation, while passing pure-`C/H` `SleeveBearing` `1.5 Å` repulsive-wall falsification (`+2.731 eV`).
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
- **End-to-End Swashplate Desmodromic CO₂ Capture Filter (`examples/recipes/co2_cam_filter.eutactic.toml`):**
  - `10,202`-atom 3-part monolithic-housing nanomachine (`0` DRC errors, zero floating parts, zero `parent` links, zero phantom return springs) combining carbon-only freezing (`freeze_elements = ["C"]` keeping surface `H`/`F` thermally mobile in full-atom MD), a dual thrust-retained `20°`-tilted swashplate rotor, a two-sided desmodromic C-yoke compression piston riding inside a sealed barrel (`0` downward blow-by), and a 3-pore `3.70 Å` polar fluorinated molecular-sieve membrane over `16 CO₂ + 16 H₂` explicit syngas: drives only the swashplate rotor (`509.4°`), reciprocating the piston **`+4.58 Å` up / `4.87 Å` return** purely via atomic contact to compress the chamber to **`51.3 MPa`**, trapping **`16/16 CO₂` (`0` escaped)** while permeating purified **`H₂`** through the sieve (**`9.79e-6`** First-Law residual, flat `0°`-tilt negative control passes, and rotor retains `axial = -20 pm, tilt = 3.1°` in unconstrained Free 6-DOF).
- **End-to-End Concentric CNT Molecular Pump (`examples/recipes/molecular_pump.eutactic.toml`):**
  - `3,581`-atom 3-part compressor pairing a concentric `(17,17)` CNT cylinder liner (covalently welded to a diamondoid valve-seat flange + 3-pillar overhead atomic lift-limiter cage) with a concentric `(12,12)` CNT piston skirt (`3.39 Å` graphite-spacing seal, `0` DRC errors, `0` rim wedging, `0` blow-by): drives **only** the piston upward; chamber pressure spikes to **`417.3 MPa`**, physically lifting the un-driven passive Si-doped check-valve cleanly within its atomic cage (**`[-0.31, +2.94] Å`**, zero bore plunge) and ejecting **`36` `Ne` molecules (`3,000 mol/ns`)** with First-Law residual **`5.14e-5`** (`r = 4 pm, tilt = 0.4°` in Free 6-DOF).
  - **Negative Control (`0` molecules, identical piston drive):** Check-valve lift stays **`0.0292 Å`** (thermal seating noise only), proving 100% of valve actuation originates from explicit molecular impacts.

---

## Engine Architecture, Stiff-Operator Hardening & Off-Thread Execution

To keep arbitrary third-party structures (`.pdb`, `.mmp`, `.mol2`, `.data` — including tight strained-shell polar bearings with `1,400–3,000` simultaneous repulsive contacts) both **thermodynamically exact** (`First Law < 1e-4`, strict `Second Law`) and **interactive at 60 fps**, the simulation stack separates topology, analytical stiff operators, fused contact kernels, and UI rendering across focused modules:

| Module | Responsibility |
| :--- | :--- |
| `eutactic-phys::multibody::{mod, spec, joints, drives, integrator, audit}` | Modularized multibody simulator: mate-to-joint compilation & corrugation torque probing (`spec`), exact Jacobi `3×3` principal inertias & DLM 6-DOF / modal runtimes (`joints`), closed-form `VelocityServo` & live joint controls (`drives`), unified r-RESPA/BAOAB stepper (`integrator`), and atomic gear-flank envelope calibration (`audit`). |
| `eutactic-phys::atomic_contact` | `256`-knot pre-scaled cubic-Hermite `r²` pair LUTs fused with Wolf/DSF electrostatics, rigid-body chord Verlet shells, flat `par_chunks(4096)` `rayon` long-range evaluation, and continuous Kish-$N_{\text{eff}}$ interfacial contact damping. |
| `eutactic-app::sim_worker` | Dedicated native background simulation thread (`eutactic-sim-worker`) with loan/reclaim ownership, `< 2 µs` latest-frame `SimSnapshot` handoff, non-blocking `MachineUiSnapshot` metadata, and live `ms/step · steps/s` HUD telemetry (`wasm32` falls back cleanly to a `6.0 ms` budget-adaptive frame loop). |

### 1. Symplectic Dual-Shell r-RESPA & Unconditionally Stable Stiff Operators

Every force and control term is partitioned by stiffness so **no stiff or velocity-dependent operator is ever integrated explicitly inside momentum kicks (`B`)**:

```text
Pure NVE / Non-Servo macro-step (dt_outer):
  B_long(dt_outer / 2)
    └─ inner_iters × [ B_short(h/2) → A(h/2) → O_bath(h) [+ O_mesh(h)] → A(h/2) → B_short(h/2) ]
  evaluate_long_only()
  B_long(dt_outer / 2)
  apply_macro_collision_damping(dt_outer)

Active VelocityServo macro-step (dt_outer):
  snapshot F_long(q₀) into pre-allocated scratch buffers (zero heap allocations per step)
    └─ inner_iters × [ B_short+long₀(h/2) → A(h/2) → O_bath(h) → O_servo(h) → A(h/2) → B_short+long₀(h/2) ]
  evaluate_long_only()                                    # long-range shell evaluated ONCE per macro-step
  trapezoidal closure: p += ½ dt_outer · (F_long(q₁) − F_long(q₀))
  apply_macro_collision_damping(dt_outer)
```

- **Exact Closed-Form `VelocityServo` (`O_servo`):** Solves the saturated linear ODE $I\,\dot{v} = \operatorname{clamp}(k_p(v_{\text{target}} - v),\, -f_{\max},\, +f_{\max})$ analytically across both saturated-ramp and exponential-relaxation regimes inside `O`, recording exact work $\Delta W_{\text{drive}} = K_{\text{after}} - K_{\text{before}}$ to machine precision. Eliminates explicit servo CFL cliffs even when $\tau_{\text{servo}} = I/k_p = 0.01\text{ fs} \ll \Delta t$, while a gain-independent kinematic barrier-resolution bound $t_{\text{barrier}} = 1.25\,I |v_{\text{target}}| / f_{\max}$ refines inner substeps only for ultra-lightweight ($I \sim 10^{-43}\text{ kg}\cdot\text{m}^2$) rotors so they climb corrugation barriers without stalling.
- **Exact Analytical `GearMesh` Damping (`O_mesh`, `IdealizedKinematic`):** Solves relative flank-velocity decay $\dot{\delta}_{\text{new}} = \dot{\delta}\,\exp(-c\,M_{\text{eff}}^{-1}\,\Delta t)$ along the exact epicyclic constraint Jacobian inside `O`, guaranteeing unconditional stability at arbitrary damping stiffness and strict Second-Law compliance ($\Delta Q_{\text{mesh}} \ge 0$).
- **Zero-Overshoot Atomic Collision Damping (`apply_macro_collision_damping`):** Executed unconditionally once per `AtomicContact` macro-step at true post-`B_long` velocities using global quadratic energy clamping $\alpha = \alpha_{\min}(1 - e^{-1/\alpha_{\min}})$ across all colliding bodies, preventing velocity sign-flip overshoot and enforcing $\Delta Q_{\text{mesh}} = K_{\text{before}} - K_{\text{after}} \ge 0$ to machine precision.

### 2. Fused Polar Contact Kernel & Continuous Kish $N_{\text{eff}}$ Interfacial Damping

- **Fused Hermite + Wolf/DSF Inner Loop:** Both pair LUTs and the shifted-force Wolf/DSF electrostatic table share a matching `256`-knot `r²` grid with pre-scaled knot tangents (`eval_r2_with_wolf`), halving polar table lookups. Non-modal loops exploit the exact central-force torque identity $\boldsymbol{\tau}_b = -\boldsymbol{\tau}_a + (\mathbf{c}_b - \mathbf{c}_a) \times \mathbf{F}$ to cut inner-loop cross products in half, dispatch flat `par_chunks(4096)` across `rayon` cores, and use tight rigid-body chord Verlet skins (`0.85 Å` short / `1.0 Å` long).
- **Scale-Invariant, Grazing-Continuous Contact Damping:** For $N$ parallel interfacial contact springs ($K_{\text{tot}} = N k$), per-pair critical damping scales as $C_{\text{crit}} / N = 2\sqrt{M k}/\sqrt{N}$, making the ringdown decay rate $\gamma = C_{\text{eff}}/M$ strictly invariant to both bearing length $L$ and shell radius $R$. Instead of dividing by the discontinuous integer active-pair count, `AtomicContactEngine` normalizes by the **continuous Kish effective contact count**:

$$N_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}, \qquad w_i = \left(\frac{r_{\text{rep}} - r_i}{r_{\text{rep}}}\right)^2$$

  When all active contacts share equal overlap, $N_{\text{eff}} \equiv N$ identically; when grazing atoms barely cross $r_{\text{rep}}$, $w_i \to 0$ keeps $N_{\text{eff}}$ $C^1$-smooth with zero discontinuous damping jumps.

### 3. Dedicated Background Simulation Worker & Live Throughput HUD

On native desktop builds, `WorkbenchState` uses a **loan/reclaim ownership model** with `MachineSimWorker` (`crates/eutactic-app/src/sim_worker.rs`):
- When live playback starts, `MultibodySimulation` is moved onto a lazily spawned `eutactic-sim-worker` OS thread that steps in adaptive `1–3`-step bursts (`≤ 3.5 ms` per burst for instant responsiveness) and publishes `SimSnapshot` (`part_transforms`, `fluid_sites`, `telemetry`, and rolling `ms/step` / `steps/s`) into an `Arc<Mutex<Option<SimSnapshot>>>` latest-frame slot.
- On every display frame, `on_pre_render` performs a non-blocking `< 2 µs` swap of the latest snapshot while `MachineUiSnapshot` serves inspector controls and 3D drive overlays without locking the worker — keeping viewport orbiting locked at `60–120 fps` even on `100k+`-atom assemblies.
- Live temperature, drive-scale, and pacing changes stream directly over the worker command channel; joint edits, `Pause`, `Reset`, `Step +200`, `workflow_e2e`, and headless video capture reclaim exclusive synchronous ownership in `< 4 ms`.
- The `Machine Sim` **First-Law & Energetics** card surfaces a live tabular `Throughput X.XX ms/step · NNN steps/s` (or `µs/step` below `0.10 ms`) readout so performance regressions are visible immediately.

### 4. Adversarial Invariant, Throughput & Cross-Tier Parity Gates

Every PR and release check enforces mechanical invariants across synthetic adversarial stress mechanisms (`crates/eutactic-phys/tests/physics_gates.rs`) and real multi-part presets/recipes (`crates/eutactic-cad/tests/cross_tier_parity.rs`):

| Automated Verification Gate | What It Proves | Measured Result (Apple M4 Release) |
| :--- | :--- | :--- |
| **Cross-Product Matrix (`physics_gates`)** | `(1-DOF, 6-DOF, Modal, Fluid) × (0 K NVE, 300 K BAOAB) × (0×, 1×, 2× drive)` on off-origin tight polar `C/N/O/S/H` bearing | First Law `< 1e-5` (NVE) / `< 1e-4` (driven); strict `ΔQ_mesh > 0` when contacting; zero stall/ejection |
| **Timestep Convergence & Stiff-Servo Sweep** | `dt` vs. `dt/2` trajectory/energy agreement + `τ_servo ∈ {0.01, 1, 15, 100} fs` at fixed `dt = 25 fs` | Zero splitting drift; flat Verlet rebuilds & `< 1e-4` First Law across `10⁴×` gain sweep |
| **Ultra-Lightweight Rotor & Near-Overlap Survival** | `16`-atom rotor (`I ~ 1.5e-43 kg·m²`), `min_d ≈ 1.95 Å` high-strain start, and pure atomic-contact gear train | Continuous barrier-climbing spin in 1-DOF & 6-DOF; zero NaN; counter-rotating atomic tooth drive |
| **Release Throughput & Verlet Gate (CI)** | `2,816`-atom tight polar bearing (`2,957` repulsive pairs) & `10,256`-atom atomic gears | **`967 µs/step`** 1-DOF (`1st Law 4.6e-6`), **`764 µs/step`** 6-DOF (`4.4e-6`), **`302 µs/step`** `10.3k` gears |
| **Live External PDB Metal Verification** | `large_bearing.pdb` (`2,808` atoms, `C/N/O/S/H`, `1,422` repulsive pairs) on `eutactic-sim-worker` | **`0.38 ms/step · 2,396 steps/s`** (`1st Law 1.3e-5`, `553.1° @ 4.16 GHz`) at locked **`60 fps`** |
| **4-Archetype Cross-Tier Parity (`cross_tier_parity`)** | `AtomicContact` vs. full-atom FIRE/MD & rigid UFF PMF across diamondoid, heteroatomic, `90°` gears, and fluid recipes | `SleeveBearing` `13.1%` PMF / `0.102 Å` gap; `HeteroatomicBearing` `0.068 Å` gap; `OrthogonalGears` `24.4° → 16.1°`; fluid recipes `8.5e-6–1.6e-5` First Law |

---

## Two-Scale Conservative Neural Δ-Solver (Full-Atom GPU MD & FIRE)

When you promote a mechanism from `AtomicContact` to full-atomistic **GPU FIRE (`F`)**, **300 K Langevin MD (`M` / `Atom MD`)**, **`6×6` Stiffness**, or **Kinematic PMF**, `eutactic` runs a pure-Rust + WebGPU **two-scale conservative neural Δ-potential** (see [Two-Scale Neural Δ-Solvers & Training Guide](NEURAL_SOLVERS.md) for the full architecture, teacher provenance, constrained Stage-A fitting, and reproducible CUDA/MLX training workflows):

$$E_{\text{total}} = E_{\text{UFF}} + \Delta E_{\text{intra}}(\mathbf{r};\, \text{part}_i = \text{part}_j) + \Delta E_{\text{inter}}(\mathbf{r};\, \text{part}_i \neq \text{part}_j), \qquad \mathbf{F} = -\nabla E_{\text{total}}$$

- **Exact `0.000 meV` covalent leakage across sliding interfaces:** Intra-part $E(3)$-equivariant Cartesian $L = 0, 1, 2$ ACE-MLP (`r_cut = 3.2–4.2 Å`) corrects covalent bonding and strain strictly within each part, while the dedicated inter-part channel (`r_cut = 6.5 Å` for `ORB3-D3 v2`, `10.5 Å` for `AIREBO C/H`) fits isolated `meV`-scale sliding barriers with single-well Pauli-wall monotonicity.
- **Zero Python / PyTorch / CUDA runtime dependencies:** Embedded directly in native and WebGPU builds (`40.4 KB` `C/H` `AIREBO` pack + `278.2 KB` `.edelta` 9-element `ORB-v3 + PBE-D3(BJ)` `v2` pack).

| Benchmark (vs. live LAMMPS `CH.airebo` / `ORB-v3 + PBE-D3(BJ)`) | Classical `UFF` | `eutactic` Two-Scale Δ-NN | Reference |
| :--- | ---: | ---: | ---: |
| Diamondoid sliding slabs PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `20.1 meV` | **`47.7 meV`** (`0.01 meV` RMSE) | `47.7 meV` (`AIREBO`) |
| Unseen coaxial CNT axial PMF barrier (`2.65 Å`, `C/H` `40.4 KB`) | `4.7 meV` | **`14.0 meV`** (`0.01 meV` RMSE) | `14.0 meV` (`AIREBO`) |
| 9-elem DFT `v2` (`278.2 KB`) median `\|ΔF\|` on `sliding_slabs_ch` / `sliding_cl_cl` / `Si` / `Ge` | `1,209` / `1,266` / `507` / `969 meV/Å` | **`56` / `86` / `85` / `99 meV/Å`** (`6.0–21.6×`) | `ORB-v3 + PBE-D3(BJ)` |
| 9-elem DFT `v2` unseen `heldout_cyl_cnt` / `heldout_cl_cnt` / `heldout_hetero_bearing` median `\|ΔF\|` | `1,086` / `1,079` / `1,261 meV/Å` | **`170` / `269` / `539 meV/Å`** (`2.3–6.4×`) | `ORB-v3 + PBE-D3(BJ)` |
| Single-threaded CPU `f64` inference throughput (`C/H` / 9-elem DFT `v2`) | — | **`9.61` / `16.84 µs/atom`** (`104` / `59 atoms/ms`) | — |
| WGSL WebGPU compute parity vs. `f64` CPU oracle (`C/H` M4 / 9-elem `v2` RTX 5090) | — | **`5.74e-6` / `4.54e-6 eV/Å`** | — |

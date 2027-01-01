//! M5b Multiscale Reactive Sub-Box Coupling: exact `6×6` Stewart-Platform boundary spring
//! calibration, local LAMMPS AIREBO reactive driver, and pluggable localhost MLIP coupled driver.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use eutactic_core::{
    BondDiff, CarvedSubbox, DEFAULT_DYNAMIC_BOND_SCALE, Element, SubboxRole, diff_dynamic_bonds,
    infer_dynamic_bonds,
};
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::lammps::parse_thermo_log;
use crate::lammps::{LammpsPotential, ThermoSample};
use crate::mlip_client::{MlipError, MlipEvaluateRequest, MlipEvaluator, ReactiveOodSummary};
use crate::reactive_nn::{ReactiveAcePotential, ReactivePotentialError};
#[cfg(not(target_arch = "wasm32"))]
use crate::trajectory::parse_lammps_dump;
use crate::trajectory::{Trajectory, TrajectoryError};

/// Conversion factor from SI spring stiffness (`N / m`) to LAMMPS `metal` units (`eV / Å²`).
///
/// `1 N/m = 1e-20 J/Å² / 1.602176634e-19 J/eV = 0.06241509074460763 eV/Å²`.
pub const NPM_TO_EV_PER_A2: f64 = 1.0 / 16.021_766_34;

/// Conversion factor from `eV / Å` force to nanonewtons (`nN`).
pub const EV_PER_A_TO_NN: f64 = 1.602_176_634;

/// Conversion factor from `N·m / rad` rotational stiffness to `eV / rad²`.
pub const NM_PER_RAD_TO_EV_PER_RAD2: f64 = 1.0 / 1.602_176_634e-19;

/// Reactive backend selection for multiscale sub-box simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReactiveBackendKind {
    /// Bundled offline conservative `ZBL + 1-hop ACE-MLP` reactive specialist (`C, H, Ge`; pure
    /// Rust + WebAssembly, zero Python/CUDA/LAMMPS install, supports real `DCB6Ge` & `GeH₃` tips).
    NeuralMechanosynth,
    /// Local LAMMPS reactive bond-order potential (`CH.airebo`, zero cloud/GPU requirement).
    LammpsAirebo,
    /// Pluggable localhost HTTP/JSON MLIP server (MACE, ORB, Meta UMA, SevenNet).
    MlipHttp,
    /// Export calibrated LAMMPS deck + coupling JSON without invoking a solver subprocess.
    ExportOnly,
}

impl ReactiveBackendKind {
    /// Ordered list of backends for UI selectors.
    pub const ALL: [Self; 4] = [
        Self::NeuralMechanosynth,
        Self::LammpsAirebo,
        Self::MlipHttp,
        Self::ExportOnly,
    ];

    /// Ordered list of live reactive execution backends (excluding `ExportOnly`).
    pub const LIVE_ALL: [Self; 3] = [Self::NeuralMechanosynth, Self::LammpsAirebo, Self::MlipHttp];

    /// Default reactive backend for this build (`NeuralMechanosynth` when the bundled offline
    /// specialist feature is enabled, otherwise `LammpsAirebo`).
    #[must_use]
    pub const fn default_for_build() -> Self {
        #[cfg(feature = "bundled-reactive-mechanosynth")]
        {
            Self::NeuralMechanosynth
        }
        #[cfg(not(feature = "bundled-reactive-mechanosynth"))]
        {
            Self::LammpsAirebo
        }
    }

    /// Returns `true` when this backend natively supports Germanium (`Ge`) tooltips (`DCB6Ge`, `GeH₃`).
    #[must_use]
    pub const fn supports_germanium_tips(self) -> bool {
        matches!(self, Self::NeuralMechanosynth | Self::MlipHttp)
    }

    /// Plain-language display label for UI controls.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NeuralMechanosynth => "Offline Neural (C/H/Ge)",
            Self::LammpsAirebo => "LAMMPS AIREBO (Local)",
            Self::MlipHttp => "MLIP Server (Localhost HTTP)",
            Self::ExportOnly => "Export Calibrated Deck",
        }
    }

    /// Dropdown index corresponding to [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::NeuralMechanosynth => 0,
            Self::LammpsAirebo => 1,
            Self::MlipHttp => 2,
            Self::ExportOnly => 3,
        }
    }

    /// Converts a dropdown index (matching [`Self::ALL`]) into a [`ReactiveBackendKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::NeuralMechanosynth,
            1 => Self::LammpsAirebo,
            2 => Self::MlipHttp,
            3 => Self::ExportOnly,
            _ => Self::default_for_build(),
        }
    }

    /// Dropdown index corresponding to [`Self::LIVE_ALL`].
    #[must_use]
    pub const fn live_index(self) -> usize {
        match self {
            Self::NeuralMechanosynth => 0,
            Self::LammpsAirebo => 1,
            Self::MlipHttp => 2,
            Self::ExportOnly => Self::default_for_build().live_index(),
        }
    }

    /// Converts a live-only dropdown index (matching [`Self::LIVE_ALL`]) into a [`ReactiveBackendKind`].
    #[must_use]
    pub const fn from_live_index(idx: usize) -> Self {
        match idx {
            0 => Self::NeuralMechanosynth,
            1 => Self::LammpsAirebo,
            2 => Self::MlipHttp,
            _ => Self::default_for_build(),
        }
    }
}

/// Calibrated harmonic boundary springs matching the M4 hexapod arm's `6×6` Cartesian stiffness tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundarySpringCalibration {
    /// Target macroscopic `6×6` Cartesian stiffness tensor from `solve_stewart_mechanics` (`SI`).
    pub target_stiffness_6x6: [[f64; 6]; 6],
    /// Target translational stiffness diagonals `[K_xx, K_yy, K_zz]` (`N / m`).
    pub target_k_xyz_npm: [f64; 3],
    /// Per-atom distributed translational spring constants `[k_x, k_y, k_z]` (`N / m`).
    pub per_atom_k_xyz_npm: [f64; 3],
    /// Per-atom distributed translational spring constants `[k_x, k_y, k_z]` (`eV / Å²`).
    pub per_atom_k_xyz_ev_a2: [f64; 3],
    /// Number of [`SubboxRole::SpringCoupled`] tool-shank atoms sharing the load.
    pub coupled_atom_count: usize,
    /// Reference point where the `6×6` tensor is anchored (`Å`).
    pub anchor_reference_angstrom: DVec3,
    /// Induced rotational stiffness diagonals from the distributed translational springs (`nN·nm / rad`).
    pub induced_rot_stiffness_nn_nm_rad: [f64; 3],
    /// Target rotational stiffness diagonals from the M4 arm (`nN·nm / rad`).
    pub target_rot_stiffness_nn_nm_rad: [f64; 3],
}

impl BoundarySpringCalibration {
    /// Calibrates boundary harmonic springs for `subbox` against the M4 arm's `6×6` stiffness tensor.
    #[must_use]
    pub fn from_stiffness_6x6(subbox: &CarvedSubbox, stiffness_6x6: [[f64; 6]; 6]) -> Self {
        let coupled = subbox.indices_with_role(SubboxRole::SpringCoupled);
        let n_coupled = coupled.len().max(1);
        let target_k_xyz_npm = [
            stiffness_6x6[0][0].max(1.0),
            stiffness_6x6[1][1].max(1.0),
            stiffness_6x6[2][2].max(1.0),
        ];
        let per_atom_k_xyz_npm = [
            target_k_xyz_npm[0] / (n_coupled as f64),
            target_k_xyz_npm[1] / (n_coupled as f64),
            target_k_xyz_npm[2] / (n_coupled as f64),
        ];
        let per_atom_k_xyz_ev_a2 = [
            per_atom_k_xyz_npm[0] * NPM_TO_EV_PER_A2,
            per_atom_k_xyz_npm[1] * NPM_TO_EV_PER_A2,
            per_atom_k_xyz_npm[2] * NPM_TO_EV_PER_A2,
        ];

        // Compute the rotational stiffness induced by the distributed translational springs around anchor_reference.
        let mut i_rot = [0.0_f64; 3];
        for &idx in &coupled {
            if let Some(a) = subbox.assembly.atoms.get(idx) {
                let d_m = (a.position() - subbox.tool_tip_reference) * 1e-10;
                i_rot[0] +=
                    per_atom_k_xyz_npm[2] * d_m.y * d_m.y + per_atom_k_xyz_npm[1] * d_m.z * d_m.z;
                i_rot[1] +=
                    per_atom_k_xyz_npm[0] * d_m.z * d_m.z + per_atom_k_xyz_npm[2] * d_m.x * d_m.x;
                i_rot[2] +=
                    per_atom_k_xyz_npm[1] * d_m.x * d_m.x + per_atom_k_xyz_npm[0] * d_m.y * d_m.y;
            }
        }
        let induced_rot_stiffness_nn_nm_rad = [i_rot[0] * 1e18, i_rot[1] * 1e18, i_rot[2] * 1e18];
        let target_rot_stiffness_nn_nm_rad = [
            stiffness_6x6[3][3] * 1e18,
            stiffness_6x6[4][4] * 1e18,
            stiffness_6x6[5][5] * 1e18,
        ];

        Self {
            target_stiffness_6x6: stiffness_6x6,
            target_k_xyz_npm,
            per_atom_k_xyz_npm,
            per_atom_k_xyz_ev_a2,
            coupled_atom_count: coupled.len(),
            anchor_reference_angstrom: subbox.tool_tip_reference,
            induced_rot_stiffness_nn_nm_rad,
            target_rot_stiffness_nn_nm_rad,
        }
    }

    /// Evaluates the exact coupled `6×6` restoring forces (`eV / Å`) and spring potential energy (`eV`)
    /// on `coupled_indices` when the arm anchor has been driven by `drive_offset_angstrom`.
    ///
    /// Maps the 6-DOF rigid-body displacement `(Δu, Δθ)` of the coupled boundary shell through the
    /// full `6×6` stiffness tensor `K_6x6` and distributes the resulting force & torque back onto
    /// the coupled atoms, plus a gentle internal shape-preserving tether on non-rigid modes.
    #[must_use]
    pub fn evaluate_6x6_spring_forces(
        &self,
        coupled_indices: &[usize],
        ref_positions: &[DVec3],
        cur_positions: &[DVec3],
        drive_offset_angstrom: DVec3,
    ) -> (Vec<(usize, DVec3)>, f64, DVec3) {
        let n = coupled_indices.len();
        if n == 0 {
            return (Vec::new(), 0.0, DVec3::ZERO);
        }
        let inv_n = 1.0 / (n as f64);

        // Compute mean rigid translation Δu (Å) and geometry inertia tensor I_geom (Å²) about the moved anchor.
        let moved_anchor = self.anchor_reference_angstrom + drive_offset_angstrom;
        let mut du_a = DVec3::ZERO;
        let mut rel_vecs = Vec::with_capacity(n);
        let mut disp_vecs = Vec::with_capacity(n);

        for &idx in coupled_indices {
            let r0 = ref_positions.get(idx).copied().unwrap_or(DVec3::ZERO) + drive_offset_angstrom;
            let r = cur_positions.get(idx).copied().unwrap_or(r0);
            let disp = r - r0;
            du_a += disp;
            rel_vecs.push(r0 - moved_anchor);
            disp_vecs.push(disp);
        }
        du_a *= inv_n;

        // Solve linear least-squares rigid small-angle rotation Δθ (rad): I_geom * Δθ = Σ d_a × (disp_a - Δu).
        let mut i_xx = 0.0;
        let mut i_yy = 0.0;
        let mut i_zz = 0.0;
        let mut i_xy = 0.0;
        let mut i_xz = 0.0;
        let mut i_yz = 0.0;
        let mut cross_rhs = DVec3::ZERO;
        for (&d, &disp) in rel_vecs.iter().zip(disp_vecs.iter()) {
            let resid = disp - du_a;
            cross_rhs += d.cross(resid);
            let d2 = d.length_squared();
            i_xx += d2 - d.x * d.x;
            i_yy += d2 - d.y * d.y;
            i_zz += d2 - d.z * d.z;
            i_xy -= d.x * d.y;
            i_xz -= d.x * d.z;
            i_yz -= d.y * d.z;
        }
        // Add tiny regularization so collinear 2-atom edge cases stay nonsingular.
        let eps_reg = 1e-6;
        let i_mat = DMat3::from_cols(
            DVec3::new(i_xx + eps_reg, i_xy, i_xz),
            DVec3::new(i_xy, i_yy + eps_reg, i_yz),
            DVec3::new(i_xz, i_yz, i_zz + eps_reg),
        );
        let i_inv = if i_mat.determinant().abs() > 1e-12 {
            i_mat.inverse()
        } else {
            DMat3::ZERO
        };
        let dtheta = i_inv * cross_rhs;

        // Apply exact 6×6 stiffness tensor in SI: q = [Δu (m), Δθ (rad)], w = -K_6x6 * q.
        let q = [
            du_a.x * 1e-10,
            du_a.y * 1e-10,
            du_a.z * 1e-10,
            dtheta.x,
            dtheta.y,
            dtheta.z,
        ];
        let mut kq = [0.0_f64; 6];
        for (out, row) in kq.iter_mut().zip(&self.target_stiffness_6x6) {
            let mut acc = 0.0;
            for (cell, &qv) in row.iter().zip(&q) {
                acc += cell * qv;
            }
            *out = acc;
        }
        let mut energy_j = 0.0;
        for i in 0..6 {
            energy_j += 0.5 * q[i] * kq[i];
        }
        let mut energy_ev = energy_j / 1.602_176_634e-19;

        // Total restoring force (eV/Å) and torque (eV/rad = eV·Å/Å).
        let f_tot_ev_a = DVec3::new(-kq[0], -kq[1], -kq[2]) / 1.602_176_634e-9;
        let tau_tot_ev = DVec3::new(-kq[3], -kq[4], -kq[5]) / 1.602_176_634e-19;

        // Distribute exact restoring wrench onto coupled atoms:
        //   F_a = F_tot / N + (I_geom^-1 * tau_tot) × d_a   =>  Σ F_a = F_tot, Σ d_a × F_a = tau_tot!
        let omega_tau = i_inv * tau_tot_ev;
        let k_internal = [
            self.per_atom_k_xyz_ev_a2[0] * 0.25,
            self.per_atom_k_xyz_ev_a2[1] * 0.25,
            self.per_atom_k_xyz_ev_a2[2] * 0.25,
        ];

        let mut forces = Vec::with_capacity(n);
        for ((&idx, &d), &disp) in coupled_indices
            .iter()
            .zip(rel_vecs.iter())
            .zip(disp_vecs.iter())
        {
            let rigid_disp = du_a + dtheta.cross(d);
            let non_rigid = disp - rigid_disp;
            let f_rigid = f_tot_ev_a * inv_n + omega_tau.cross(d);
            let f_int = DVec3::new(
                -k_internal[0] * non_rigid.x,
                -k_internal[1] * non_rigid.y,
                -k_internal[2] * non_rigid.z,
            );
            energy_ev += 0.5
                * (k_internal[0] * non_rigid.x * non_rigid.x
                    + k_internal[1] * non_rigid.y * non_rigid.y
                    + k_internal[2] * non_rigid.z * non_rigid.z);
            forces.push((idx, f_rigid + f_int));
        }

        (forces, energy_ev, f_tot_ev_a)
    }
}

/// 3-stage mechanosynthesis approach -> dwell -> retract protocol for reactive sub-box coupling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReactiveDriveProtocol {
    /// Unit drive direction along which the tool tip approaches the workpiece (default `-Z`).
    pub approach_axis: DVec3,
    /// Total approach displacement of the arm spring anchor (`Å`; default `1.6 Å`).
    pub approach_distance_angstrom: f64,
    /// Total retraction displacement after dwell (`Å`; default `2.2 Å`).
    pub retract_distance_angstrom: f64,
    /// MD timesteps during approach (for LAMMPS AIREBO).
    pub approach_steps: usize,
    /// MD timesteps held at closest approach (for LAMMPS AIREBO).
    pub dwell_steps: usize,
    /// MD timesteps during retraction (for LAMMPS AIREBO).
    pub retract_steps: usize,
    /// Quasistatic waypoints per stage (for MLIP HTTP coupled sweeps).
    pub mlip_frames_per_stage: usize,
    /// Damped FIRE relaxation substeps per MLIP waypoint.
    pub mlip_relax_substeps: usize,
    /// Langevin bath temperature in Kelvin (`10.0..=600.0`; default `80.0 K` for crisp chemistry).
    pub temperature_k: f64,
    /// Integration timestep in picoseconds (`0.00025` = `0.25 fs` for C–H bond stretch stability).
    pub timestep_ps: f64,
    /// Trajectory dump cadence in LAMMPS steps.
    pub dump_every: usize,
    /// Include AIREBO's long-range `12-6` LJ term (`pair_style airebo 3.0 1 1` vs `3.0 0 1`).
    ///
    /// Set `false` (REBO-2 + torsion) for radical mechanosynthesis strokes so Stuart's `12-6` LJ
    /// core does not introduce the known `+12 eV` spurious barrier at `r(C–H) = 1.6 Å` before the
    /// covalent bond-order switching gate opens.
    #[serde(default = "default_enable_airebo_lj")]
    pub enable_airebo_lj: bool,
}

const fn default_enable_airebo_lj() -> bool {
    true
}

impl Default for ReactiveDriveProtocol {
    fn default() -> Self {
        Self {
            approach_axis: -DVec3::Z,
            approach_distance_angstrom: 2.65,
            retract_distance_angstrom: 3.10,
            approach_steps: 1_000,
            dwell_steps: 500,
            retract_steps: 1_200,
            mlip_frames_per_stage: 8,
            mlip_relax_substeps: 20,
            temperature_k: 80.0,
            timestep_ps: 0.0005,
            dump_every: 100,
            enable_airebo_lj: true,
        }
    }
}

/// Rendered calibrated reactive LAMMPS deck (`atoms.data`, `in.lmp`, `coupling.json`).
#[derive(Debug, Clone)]
pub struct ReactiveLammpsDeck {
    /// LAMMPS `atoms.data` file text.
    pub data_file: String,
    /// LAMMPS `in.lmp` script with calibrated anisotropic harmonic boundary springs.
    pub input_script: String,
    /// Pretty-printed JSON summary of boundary roles and `6×6` stiffness calibration.
    pub coupling_json: String,
    /// Species order mapped to LAMMPS atom types `1..=K`.
    pub species_order: Vec<Element>,
}

/// Complete telemetry & trajectory output from a multiscale reactive sub-box run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReactiveRunReport {
    /// Backend display label (e.g. `"LAMMPS AIREBO (Local)"` or `"MLIP HTTP"`).
    pub backend_name: String,
    /// Active potential / ML model identifier (e.g. `"CH.airebo"` or `"mace-off23-medium"`).
    pub model_name: String,
    /// Calibrated M4 boundary spring parameters.
    pub calibration: BoundarySpringCalibration,
    /// Recorded reactive trajectory (ready for Trajectory drawer playback + dynamic bonds).
    pub trajectory: Trajectory,
    /// Per-frame dynamic covalent bond diffs against frame 0.
    pub frame_bond_diffs: Vec<BondDiff>,
    /// Covalent bond count in frame 0.
    pub initial_bond_count: usize,
    /// Covalent bond count in final frame.
    pub final_bond_count: usize,
    /// Bonds formed between frame 0 and final frame.
    pub bonds_formed_final: Vec<(usize, usize)>,
    /// Bonds broken between frame 0 and final frame.
    pub bonds_broken_final: Vec<(usize, usize)>,
    /// Maximum reactive bond-change count (`formed + broken`) observed at any frame.
    pub peak_bond_changes: usize,
    /// Peak net boundary-spring restoring force magnitude on the tool shank (`nN`).
    pub peak_tip_force_nn: f64,
    /// Initial potential energy (`eV`), if reported by the backend.
    pub initial_energy_ev: Option<f64>,
    /// Final potential energy (`eV`), if reported by the backend.
    pub final_energy_ev: Option<f64>,
    /// Parsed LAMMPS thermo samples (empty for MLIP runs).
    pub thermo_samples: Vec<ThermoSample>,
    /// Output directory where the deck/trajectory were written (if persisted).
    pub output_dir: Option<PathBuf>,
    /// Optional epistemic OOD domain-of-applicability summary across the reactive trajectory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_report: Option<ReactiveOodSummary>,
}

/// Errors returned while exporting or executing multiscale reactive sub-box coupling.
#[derive(Debug, Error)]
pub enum ReactiveError {
    /// Carved sub-box has zero atoms.
    #[error("Reactive sub-box is empty; widen the sub-box radius or choose another region.")]
    EmptySubbox,
    /// Sub-box contains elements not supported by AIREBO (`C`, `H`).
    #[error(
        "Element {0} is not supported by LAMMPS AIREBO (which supports Carbon and Hydrogen). Use the localhost MLIP adapter for heteroatomic reactive chemistry."
    )]
    UnsupportedAireboElement(&'static str),
    /// Local LAMMPS executable was not found.
    #[error(
        "Local LAMMPS executable (`lmp_serial` or `lmp`) was not found. Install LAMMPS (e.g. `brew install lammps`) or choose Export Calibrated Deck."
    )]
    LammpsNotFound,
    /// Local `CH.airebo` potential table was not found.
    #[error(
        "LAMMPS potential file `CH.airebo` was not found. Set `LAMMPS_POTENTIALS` or pass `--potential-dir`."
    )]
    PotentialNotFound,
    /// LAMMPS exited with a non-zero status code.
    #[error("LAMMPS exited with status {code}: {stderr}")]
    LammpsFailed {
        /// Process exit code.
        code: i32,
        /// Tail of stderr / stdout diagnostic output.
        stderr: String,
    },
    /// MLIP HTTP transport or protocol error.
    #[error(transparent)]
    Mlip(#[from] MlipError),
    /// Offline reactive neural specialist error (e.g. unsupported element or missing custom pack).
    #[error(transparent)]
    Neural(#[from] ReactivePotentialError),
    /// Trajectory parse error.
    #[error(transparent)]
    Trajectory(#[from] TrajectoryError),
    /// Filesystem I/O error.
    #[error("Filesystem error during reactive coupling: {0}")]
    Io(#[from] std::io::Error),
    /// Feature unavailable in WebAssembly builds.
    #[error(
        "Live LAMMPS and MLIP subprocess/socket execution requires the native desktop app or CLI. Use Export Calibrated Deck on WebGPU."
    )]
    UnsupportedOnWasm,
}

/// Generates a calibrated reactive LAMMPS AIREBO deck with anisotropic harmonic boundary springs
/// matched to the M4 Stewart Platform's `6×6` stiffness tensor and 3-stage approach/dwell/retract driving.
pub fn export_reactive_subbox_lammps_deck(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    potential: LammpsPotential,
    potential_dir: Option<&str>,
) -> Result<ReactiveLammpsDeck, ReactiveError> {
    if subbox.assembly.atoms.is_empty() {
        return Err(ReactiveError::EmptySubbox);
    }
    let pot = match potential {
        LammpsPotential::AireboMorse => LammpsPotential::AireboMorse,
        _ => LammpsPotential::Airebo,
    };

    let mut species_map: BTreeMap<Element, usize> = BTreeMap::new();
    for atom in &subbox.assembly.atoms {
        if !matches!(atom.element, Element::C | Element::H) {
            return Err(ReactiveError::UnsupportedAireboElement(
                atom.element.display_name(),
            ));
        }
        species_map.entry(atom.element).or_insert(0);
    }
    let species_order: Vec<Element> = species_map.keys().copied().collect();
    for (idx, elem) in species_order.iter().enumerate() {
        if let Some(slot) = species_map.get_mut(elem) {
            *slot = idx + 1;
        }
    }

    let positions = subbox.assembly.posed_positions();
    let bounds = subbox
        .assembly
        .posed_bounds()
        .ok_or(ReactiveError::EmptySubbox)?;
    let pad = 12.0;
    let lo = bounds.min - DVec3::splat(pad);
    let hi = bounds.max + DVec3::splat(pad);

    let mut data = String::with_capacity(subbox.assembly.atoms.len() * 64 + 1024);
    let _ = writeln!(
        data,
        "# Calibrated M5b Reactive Sub-Box ({})",
        subbox.assembly.name
    );
    let _ = writeln!(data);
    let _ = writeln!(data, "{} atoms", subbox.assembly.atoms.len());
    let _ = writeln!(data, "{} atom types", species_order.len());
    let _ = writeln!(data);
    let _ = writeln!(data, "{:.6} {:.6} xlo xhi", lo.x, hi.x);
    let _ = writeln!(data, "{:.6} {:.6} ylo yhi", lo.y, hi.y);
    let _ = writeln!(data, "{:.6} {:.6} zlo zhi", lo.z, hi.z);
    let _ = writeln!(data);
    let _ = writeln!(data, "Masses");
    let _ = writeln!(data);
    for (idx, elem) in species_order.iter().enumerate() {
        let _ = writeln!(
            data,
            "{} {:.6} # {}",
            idx + 1,
            elem.mass_amu(),
            elem.symbol()
        );
    }
    let _ = writeln!(data);
    let _ = writeln!(data, "Atoms # atomic");
    let _ = writeln!(data);

    let mut fixed_ids: Vec<usize> = Vec::new();
    let mut spring_ids: Vec<usize> = Vec::new();
    for (idx, (atom, pos)) in subbox
        .assembly
        .atoms
        .iter()
        .zip(positions.iter())
        .enumerate()
    {
        let lmp_id = idx + 1;
        let type_id = species_map.get(&atom.element).copied().unwrap_or(1);
        let _ = writeln!(
            data,
            "{} {} {:.6} {:.6} {:.6}",
            lmp_id, type_id, pos.x, pos.y, pos.z
        );
        let role = subbox.roles.get(idx).copied().unwrap_or(SubboxRole::Active);
        if role == SubboxRole::BoundaryFixed
            || atom.flags.contains(eutactic_core::AtomFlags::FROZEN)
        {
            fixed_ids.push(lmp_id);
        } else if role == SubboxRole::SpringCoupled {
            spring_ids.push(lmp_id);
        }
    }

    let pot_path = match potential_dir {
        Some(dir) if !dir.trim().is_empty() => {
            format!("{}/{}", dir.trim_end_matches('/'), pot.potential_filename())
        }
        _ => pot.potential_filename().to_string(),
    };
    let species_syms: String = species_order
        .iter()
        .map(|e| e.symbol())
        .collect::<Vec<_>>()
        .join(" ");

    let axis = protocol.approach_axis.normalize_or(-DVec3::Z);
    let kx = calibration.per_atom_k_xyz_ev_a2[0];
    let ky = calibration.per_atom_k_xyz_ev_a2[1];
    let kz = calibration.per_atom_k_xyz_ev_a2[2];

    let mut script = String::with_capacity(4096);
    let _ = writeln!(
        script,
        "# M5b Multiscale Reactive Sub-Box LAMMPS AIREBO Deck"
    );
    let _ = writeln!(
        script,
        "# Calibrated Hexapod Arm Stiffness: K_xyz = {:.2} / {:.2} / {:.2} N/m ({} coupled shank atoms)",
        calibration.target_k_xyz_npm[0],
        calibration.target_k_xyz_npm[1],
        calibration.target_k_xyz_npm[2],
        calibration.coupled_atom_count
    );
    let _ = writeln!(script, "units           metal");
    let _ = writeln!(script, "dimension       3");
    let _ = writeln!(script, "boundary        f f f");
    let _ = writeln!(script, "atom_style      atomic");
    let _ = writeln!(script);
    let _ = writeln!(script, "read_data       atoms.data");
    let _ = writeln!(script);
    let pair_line = if pot == LammpsPotential::Airebo && !protocol.enable_airebo_lj {
        "pair_style      airebo 3.0 0 1"
    } else {
        pot.pair_style_line()
    };
    let _ = writeln!(script, "{pair_line}");
    let _ = writeln!(script, "pair_coeff      * * {} {}", pot_path, species_syms);
    let _ = writeln!(script);
    let _ = writeln!(script, "neighbor        2.0 bin");
    let _ = writeln!(script, "neigh_modify    every 1 delay 0 check yes");
    let _ = writeln!(script);

    if !fixed_ids.is_empty() {
        let _ = writeln!(
            script,
            "group           fixed_base id {}",
            compact_id_ranges(&fixed_ids)
        );
        let _ = writeln!(script, "group           mobile subtract all fixed_base");
        let _ = writeln!(
            script,
            "fix             pin_base fixed_base setforce 0.0 0.0 0.0"
        );
    } else {
        let _ = writeln!(script, "group           mobile union all");
    }

    if !spring_ids.is_empty() {
        let _ = writeln!(
            script,
            "group           spring_shank id {}",
            compact_id_ranges(&spring_ids)
        );
        let _ = writeln!(
            script,
            "fix             ref_pos spring_shank store/state 0 x y z"
        );
    }
    let _ = writeln!(script);

    let _ = writeln!(script, "thermo          {}", protocol.dump_every.max(25));
    let _ = writeln!(script, "thermo_style    custom step temp pe ke etotal");
    let _ = writeln!(script);

    // Stage 0: Initial relaxation under calibrated boundary springs at zero drive offset.
    if !spring_ids.is_empty() {
        let _ = writeln!(
            script,
            "# Calibrated anisotropic harmonic springs (eV/A^2 per coupled atom)"
        );
        let _ = writeln!(script, "variable        ox equal 0.0");
        let _ = writeln!(script, "variable        oy equal 0.0");
        let _ = writeln!(script, "variable        oz equal 0.0");
        let _ = writeln!(
            script,
            "variable        spr_fx atom -{kx:.8}*(x-(f_ref_pos[1]+v_ox))"
        );
        let _ = writeln!(
            script,
            "variable        spr_fy atom -{ky:.8}*(y-(f_ref_pos[2]+v_oy))"
        );
        let _ = writeln!(
            script,
            "variable        spr_fz atom -{kz:.8}*(z-(f_ref_pos[3]+v_oz))"
        );
        let _ = writeln!(
            script,
            "variable        spr_pe atom 0.5*({kx:.8}*(x-(f_ref_pos[1]+v_ox))^2+{ky:.8}*(y-(f_ref_pos[2]+v_oy))^2+{kz:.8}*(z-(f_ref_pos[3]+v_oz))^2)"
        );
        let _ = writeln!(
            script,
            "fix             arm_springs spring_shank addforce v_spr_fx v_spr_fy v_spr_fz energy v_spr_pe"
        );
        let _ = writeln!(script, "fix_modify      arm_springs energy yes");
        let _ = writeln!(script);
    }

    let _ = writeln!(
        script,
        "# Stage 0: Relax initial sub-box under boundary springs"
    );
    let _ = writeln!(script, "min_style       cg");
    let _ = writeln!(script, "minimize        1.0e-5 1.0e-6 250 2000");
    let _ = writeln!(script, "reset_timestep  0");
    let _ = writeln!(script);

    if protocol.dump_every > 0 {
        let _ = writeln!(
            script,
            "dump            traj all custom {} dump.lammpstrj id type x y z",
            protocol.dump_every
        );
        let _ = writeln!(script, "dump_modify     traj sort id");
        let _ = writeln!(script);
    }

    let _ = writeln!(script, "timestep        {:.6}", protocol.timestep_ps);
    let _ = writeln!(
        script,
        "velocity        mobile create {:.2} 515042 mom yes rot no dist gaussian",
        protocol.temperature_k
    );
    let tdamp = (protocol.timestep_ps * 200.0).max(0.10);
    let _ = writeln!(
        script,
        "fix             bath mobile langevin {:.2} {:.2} {:.4} 918273",
        protocol.temperature_k, protocol.temperature_k, tdamp
    );
    let _ = writeln!(script, "fix             int mobile nve");
    let _ = writeln!(script);

    // Stage 1: Approach
    if protocol.approach_steps > 0 {
        let s_app = protocol.approach_steps as f64;
        let dx = axis.x * protocol.approach_distance_angstrom;
        let dy = axis.y * protocol.approach_distance_angstrom;
        let dz = axis.z * protocol.approach_distance_angstrom;
        if !spring_ids.is_empty() {
            let _ = writeln!(
                script,
                "# Stage 1: Driven approach ({:.3} A along approach axis)",
                protocol.approach_distance_angstrom
            );
            let _ = writeln!(script, "variable        ox delete");
            let _ = writeln!(script, "variable        oy delete");
            let _ = writeln!(script, "variable        oz delete");
            let _ = writeln!(
                script,
                "variable        ox equal ({dx:.6})*(step/{s_app:.1})"
            );
            let _ = writeln!(
                script,
                "variable        oy equal ({dy:.6})*(step/{s_app:.1})"
            );
            let _ = writeln!(
                script,
                "variable        oz equal ({dz:.6})*(step/{s_app:.1})"
            );
        }
        let _ = writeln!(script, "run             {}", protocol.approach_steps);
        let _ = writeln!(script);
    }

    // Stage 2: Dwell at closest approach
    let d_app = axis * protocol.approach_distance_angstrom;
    if protocol.dwell_steps > 0 {
        if !spring_ids.is_empty() {
            let _ = writeln!(script, "# Stage 2: Reactive dwell at closest approach");
            let _ = writeln!(script, "variable        ox delete");
            let _ = writeln!(script, "variable        oy delete");
            let _ = writeln!(script, "variable        oz delete");
            let _ = writeln!(script, "variable        ox equal {:.6}", d_app.x);
            let _ = writeln!(script, "variable        oy equal {:.6}", d_app.y);
            let _ = writeln!(script, "variable        oz equal {:.6}", d_app.z);
        }
        let _ = writeln!(script, "run             {}", protocol.dwell_steps);
        let _ = writeln!(script);
    }

    // Stage 3: Retract
    if protocol.retract_steps > 0 {
        let start_step = (protocol.approach_steps + protocol.dwell_steps) as f64;
        let s_ret = protocol.retract_steps as f64;
        let rx = -axis.x * protocol.retract_distance_angstrom;
        let ry = -axis.y * protocol.retract_distance_angstrom;
        let rz = -axis.z * protocol.retract_distance_angstrom;
        if !spring_ids.is_empty() {
            let _ = writeln!(
                script,
                "# Stage 3: Controlled retraction ({:.3} A)",
                protocol.retract_distance_angstrom
            );
            let _ = writeln!(script, "variable        ox delete");
            let _ = writeln!(script, "variable        oy delete");
            let _ = writeln!(script, "variable        oz delete");
            let _ = writeln!(
                script,
                "variable        ox equal {:.6}+({rx:.6})*((step-{start_step:.1})/{s_ret:.1})",
                d_app.x
            );
            let _ = writeln!(
                script,
                "variable        oy equal {:.6}+({ry:.6})*((step-{start_step:.1})/{s_ret:.1})",
                d_app.y
            );
            let _ = writeln!(
                script,
                "variable        oz equal {:.6}+({rz:.6})*((step-{start_step:.1})/{s_ret:.1})",
                d_app.z
            );
        }
        let _ = writeln!(script, "run             {}", protocol.retract_steps);
    }

    let coupling_payload = serde_json::json!({
        "assembly_name": subbox.assembly.name,
        "atom_count": subbox.assembly.atoms.len(),
        "active_count": subbox.active_count,
        "spring_coupled_count": subbox.spring_coupled_count,
        "boundary_fixed_count": subbox.boundary_fixed_count,
        "cap_hydrogen_count": subbox.cap_hydrogen_count,
        "severed_bonds_capped": subbox.severed_bonds_capped,
        "calibration": calibration,
        "protocol": protocol,
    });
    let coupling_json =
        serde_json::to_string_pretty(&coupling_payload).unwrap_or_else(|_| "{}".to_string());

    Ok(ReactiveLammpsDeck {
        data_file: data,
        input_script: script,
        coupling_json,
        species_order,
    })
}

/// Writes `atoms.data`, `in.lmp`, and `coupling.json` to `dir`.
pub fn write_reactive_lammps_deck(
    deck: &ReactiveLammpsDeck,
    dir: &Path,
) -> Result<(), ReactiveError> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("atoms.data"), &deck.data_file)?;
    std::fs::write(dir.join("in.lmp"), &deck.input_script)?;
    std::fs::write(dir.join("coupling.json"), &deck.coupling_json)?;
    Ok(())
}

/// Discovers a local LAMMPS executable (`lmp_serial`, `lmp`, or `lmp_mpi`) if installed.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn discover_local_lammps_binary() -> Option<PathBuf> {
    let candidates = [
        "/opt/homebrew/bin/lmp_serial",
        "/usr/local/bin/lmp_serial",
        "/opt/homebrew/bin/lmp",
        "/usr/local/bin/lmp",
        "/usr/bin/lmp",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            for bin in ["lmp_serial", "lmp", "lmp_mpi"] {
                let p = dir.join(bin);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Discovers the directory containing LAMMPS potential files (`CH.airebo`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn discover_lammps_potential_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("LAMMPS_POTENTIALS") {
        let p = PathBuf::from(env_dir);
        if p.join("CH.airebo").is_file() {
            return Some(p);
        }
    }
    let candidates = [
        "/opt/homebrew/share/lammps/potentials",
        "/usr/local/share/lammps/potentials",
        "/usr/share/lammps/potentials",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.join("CH.airebo").is_file() {
            return Some(p);
        }
    }
    None
}

/// Runs the calibrated multiscale reactive sub-box live in local LAMMPS `AIREBO`, parses the
/// resulting trajectory, and performs per-frame dynamic covalent bond inference.
pub fn run_lammps_reactive_subbox(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    work_dir: &Path,
    lammps_bin_override: Option<&Path>,
    potential_dir_override: Option<&str>,
) -> Result<ReactiveRunReport, ReactiveError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (
            subbox,
            calibration,
            protocol,
            work_dir,
            lammps_bin_override,
            potential_dir_override,
        );
        Err(ReactiveError::UnsupportedOnWasm)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let lmp_bin = lammps_bin_override
            .map(Path::to_path_buf)
            .or_else(discover_local_lammps_binary)
            .ok_or(ReactiveError::LammpsNotFound)?;

        let pot_dir_owned = potential_dir_override
            .map(str::to_string)
            .or_else(|| discover_lammps_potential_dir().map(|p| p.to_string_lossy().into_owned()))
            .ok_or(ReactiveError::PotentialNotFound)?;

        let deck = export_reactive_subbox_lammps_deck(
            subbox,
            calibration,
            protocol,
            LammpsPotential::Airebo,
            Some(&pot_dir_owned),
        )?;
        write_reactive_lammps_deck(&deck, work_dir)?;

        let output = std::process::Command::new(&lmp_bin)
            .current_dir(work_dir)
            .args(["-in", "in.lmp", "-log", "log.lammps"])
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let tail = if stderr.trim().is_empty() {
                stdout
                    .lines()
                    .rev()
                    .take(8)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                stderr
                    .lines()
                    .rev()
                    .take(8)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            return Err(ReactiveError::LammpsFailed {
                code: output.status.code().unwrap_or(-1),
                stderr: tail,
            });
        }

        let dump_text = std::fs::read_to_string(work_dir.join("dump.lammpstrj"))?;
        let mut traj = parse_lammps_dump("LAMMPS AIREBO Reactive Sub-Box", &dump_text)?;

        let log_text = std::fs::read_to_string(work_dir.join("log.lammps")).unwrap_or_default();
        let thermo_samples = parse_thermo_log(&log_text);

        // Attach matching potential energies onto trajectory frames by nearest timestep.
        for frame in &mut traj.frames {
            if let Some(sample) = thermo_samples
                .iter()
                .min_by_key(|s| s.step.abs_diff(frame.step))
                && sample.step.abs_diff(frame.step) <= protocol.dump_every as u64
            {
                frame.energy_ev = Some(sample.pe_ev);
            }
        }

        let peak_tip_force_nn = estimate_peak_tip_force_nn(subbox, calibration, protocol, &traj);

        Ok(finalize_reactive_report(
            "LAMMPS AIREBO (Local)",
            "CH.airebo",
            subbox,
            calibration.clone(),
            traj,
            peak_tip_force_nn,
            thermo_samples,
            Some(work_dir.to_path_buf()),
            None,
        ))
    }
}

/// Runs the calibrated multiscale reactive sub-box offline using the compact pure-Rust
/// `ZBL + 1-hop ACE-MLP` reactive mechanosynthesis specialist (`C, H, Ge`), requiring zero
/// Python, CUDA, or LAMMPS installation and working identically on desktop and WebAssembly.
pub fn run_neural_reactive_subbox(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    weights_path: Option<&Path>,
) -> Result<ReactiveRunReport, ReactiveError> {
    let pot = ReactiveAcePotential::load_or_bundled(weights_path)?;
    run_evaluator_reactive_subbox(
        subbox,
        calibration,
        protocol,
        &pot,
        ReactiveBackendKind::NeuralMechanosynth.display_name(),
    )
}

/// Runs the calibrated multiscale reactive sub-box coupled to any [`MlipEvaluator`] (e.g.
/// [`crate::MlipHttpClient`] talking to a localhost MACE/ORB/UMA server) using exact `6×6`
/// boundary spring wrenches and BAOAB Langevin MD across approach, dwell, and retract stages.
pub fn run_mlip_reactive_subbox<E: MlipEvaluator>(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    evaluator: &E,
) -> Result<ReactiveRunReport, ReactiveError> {
    run_evaluator_reactive_subbox(
        subbox,
        calibration,
        protocol,
        evaluator,
        ReactiveBackendKind::MlipHttp.display_name(),
    )
}

fn run_evaluator_reactive_subbox<E: MlipEvaluator>(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    evaluator: &E,
    backend_label: &str,
) -> Result<ReactiveRunReport, ReactiveError> {
    if subbox.assembly.atoms.is_empty() {
        return Err(ReactiveError::EmptySubbox);
    }

    // Exact unit conversions matching `eutactic-phys::dynamics` (eV, Å, amu, fs, K).
    const EV_A_AMU_TO_A_FS2: f64 = 0.009_648_533_212;
    const KB_EV_PER_K: f64 = 8.617_333_262e-5;
    // Matches `run_lammps_reactive_subbox`'s `tdamp = 0.10 ps` (`gamma = 1 / 100 fs = 0.01 / fs`).
    const GAMMA_PER_FS: f64 = 0.01;
    const MAX_STEP_DISP_A: f64 = 0.20;

    let elements: Vec<Element> = subbox.assembly.atoms.iter().map(|a| a.element).collect();
    let masses: Vec<f64> = elements.iter().map(|e| e.mass_amu().max(1.0)).collect();
    let ref_positions = subbox.assembly.posed_positions();
    let mut cur_positions = ref_positions.clone();
    let n_atoms = cur_positions.len();
    let mut velocities = vec![DVec3::ZERO; n_atoms];
    let coupled_indices = subbox.indices_with_role(SubboxRole::SpringCoupled);
    let fixed_mask: Vec<bool> = subbox
        .assembly
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            subbox.roles.get(i) == Some(&SubboxRole::BoundaryFixed)
                || a.flags.contains(eutactic_core::AtomFlags::FROZEN)
        })
        .collect();

    let axis = protocol.approach_axis.normalize_or(-DVec3::Z);
    let n_stage = protocol.mlip_frames_per_stage.clamp(1, 40);
    let substeps = protocol.mlip_relax_substeps.clamp(1, 80);
    let n_app = n_stage * substeps;
    let n_dwell = (n_stage / 2).max(1) * substeps;
    let n_ret = ((n_stage * 3) / 2).max(n_stage) * substeps;
    let total_steps = n_app + n_dwell + n_ret;

    let dt_fs = (protocol.timestep_ps * 1000.0).clamp(0.1, 1.0);
    let temp_k = protocol.temperature_k.clamp(10.0, 600.0);
    let c1 = (-GAMMA_PER_FS * dt_fs).exp();
    let c2 = (1.0 - c1 * c1).max(0.0).sqrt();

    // Deterministic SplitMix64 + Box-Muller PRNG for reproducible finite-temperature trajectories.
    let mut rng_state = 0xE07A_C71C_005B_BA0Au64;
    let mut next_normal = || -> f64 {
        let mut next_u = || -> f64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let bits = (z ^ (z >> 31)) >> 11;
            ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = next_u().max(1e-15);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    let eval_total =
        |positions: &[DVec3],
         offset: DVec3,
         reported_model: &mut String|
         -> Result<(f64, Vec<DVec3>, f64, Option<ReactiveOodSummary>), ReactiveError> {
            let req = MlipEvaluateRequest::from_subbox(&elements, positions, 10.0);
            let resp = evaluator.evaluate(&req)?;
            if let Some(m) = resp.model_name {
                *reported_model = m;
            }
            // Match `run_lammps_reactive_subbox`'s exact per-atom anisotropic harmonic boundary springs
            // (`per_atom_k_xyz_ev_a2`) so LAMMPS and MLIP integrate the identical coupled Hamiltonian
            // without concentrating macro-arm rotational stiffness onto a few-Ångström sub-box cluster.
            let kx = calibration.per_atom_k_xyz_ev_a2[0];
            let ky = calibration.per_atom_k_xyz_ev_a2[1];
            let kz = calibration.per_atom_k_xyz_ev_a2[2];
            let mut spring_e = 0.0_f64;
            let mut f_tot_ev_a = DVec3::ZERO;
            let mut total_f: Vec<DVec3> = resp
                .forces_ev_per_angstrom
                .iter()
                .map(|f| DVec3::new(f[0], f[1], f[2]))
                .collect();
            for &idx in &coupled_indices {
                if let (Some(&r0), Some(&r), Some(slot)) = (
                    ref_positions.get(idx),
                    positions.get(idx),
                    total_f.get_mut(idx),
                ) {
                    let d = r - (r0 + offset);
                    let sf = DVec3::new(-kx * d.x, -ky * d.y, -kz * d.z);
                    spring_e += 0.5 * (kx * d.x * d.x + ky * d.y * d.y + kz * d.z * d.z);
                    f_tot_ev_a += sf;
                    *slot += sf;
                }
            }
            for i in 0..n_atoms {
                if fixed_mask.get(i).copied().unwrap_or(false)
                    && let Some(slot) = total_f.get_mut(i)
                {
                    *slot = DVec3::ZERO;
                }
            }
            Ok((
                resp.energy_ev + spring_e,
                total_f,
                f_tot_ev_a.length() * EV_PER_A_TO_NN,
                resp.ood_summary,
            ))
        };

    let mut reported_model = evaluator.model_label();
    let (mut cur_energy, mut cur_forces, _, _) =
        eval_total(&cur_positions, DVec3::ZERO, &mut reported_model)?;

    // Stage 0: Quick overdamped quench at `offset = 0` (matching LAMMPS's `minimize` Stage 0)
    // so initial UFF->MLIP bond-length differences relax cleanly without injecting shock heat.
    let quench_steps = substeps.min(20);
    for _ in 0..quench_steps {
        for i in 0..n_atoms {
            if fixed_mask.get(i).copied().unwrap_or(false) {
                continue;
            }
            let inv_m = EV_A_AMU_TO_A_FS2 / masses[i];
            let v = velocities[i] * 0.25 + cur_forces[i] * (dt_fs * inv_m);
            let mut dr = v * dt_fs;
            let len = dr.length();
            if len > 0.06 {
                dr *= 0.06 / len;
            }
            cur_positions[i] += dr;
            velocities[i] = v;
        }
        let (e_q, f_q, _, _) = eval_total(&cur_positions, DVec3::ZERO, &mut reported_model)?;
        cur_energy = e_q;
        cur_forces = f_q;
    }
    velocities.fill(DVec3::ZERO);

    let mut peak_tip_force_nn = 0.0_f64;
    let mut ood_report: Option<ReactiveOodSummary> = None;
    let mut raw_frames: Vec<(u64, Option<f64>, Vec<DVec3>)> =
        Vec::with_capacity(n_stage * 2 + (n_stage / 2).max(1) + 2);
    raw_frames.push((0, Some(cur_energy), cur_positions.clone()));

    let at_approach = axis * protocol.approach_distance_angstrom;
    for step in 1..=total_steps {
        let offset = if step <= n_app {
            let u = (step as f64) / (n_app as f64);
            axis * (protocol.approach_distance_angstrom * u)
        } else if step <= n_app + n_dwell {
            at_approach
        } else {
            let u = ((step - n_app - n_dwell) as f64) / (n_ret as f64);
            at_approach - axis * (protocol.retract_distance_angstrom * u)
        };

        // B (half-kick) + A (half-drift) + O (Ornstein-Uhlenbeck thermostat) + A (half-drift).
        for i in 0..n_atoms {
            if fixed_mask.get(i).copied().unwrap_or(false) {
                continue;
            }
            let inv_m = EV_A_AMU_TO_A_FS2 / masses[i];
            let mut v = velocities[i] + cur_forces[i] * (0.5 * dt_fs * inv_m);
            let mut dr1 = v * (0.5 * dt_fs);
            let l1 = dr1.length();
            if l1 > MAX_STEP_DISP_A {
                dr1 *= MAX_STEP_DISP_A / l1;
            }
            cur_positions[i] += dr1;

            let sigma = (KB_EV_PER_K * temp_k * inv_m).sqrt();
            let noise = DVec3::new(next_normal(), next_normal(), next_normal());
            v = v * c1 + noise * (c2 * sigma);

            let mut dr2 = v * (0.5 * dt_fs);
            let l2 = dr2.length();
            if l2 > MAX_STEP_DISP_A {
                dr2 *= MAX_STEP_DISP_A / l2;
            }
            cur_positions[i] += dr2;
            velocities[i] = v;
        }

        let (e_next, f_next, tip_f_nn, step_ood) =
            eval_total(&cur_positions, offset, &mut reported_model)?;
        cur_energy = e_next;
        cur_forces = f_next;
        peak_tip_force_nn = peak_tip_force_nn.max(tip_f_nn);
        if let Some(ref s_ood) = step_ood {
            if let Some(ref mut acc) = ood_report {
                acc.merge(s_ood);
            } else {
                ood_report = Some(s_ood.clone());
            }
        }

        // Second B (half-kick).
        for i in 0..n_atoms {
            if fixed_mask.get(i).copied().unwrap_or(false) {
                continue;
            }
            let inv_m = EV_A_AMU_TO_A_FS2 / masses[i];
            velocities[i] += cur_forces[i] * (0.5 * dt_fs * inv_m);
        }

        if step % substeps == 0 && step < total_steps {
            raw_frames.push((step as u64, Some(cur_energy), cur_positions.clone()));
        }
    }

    // Final short overdamped settle at the fully retracted pose so hot newly formed C-H / C-C
    // bonds cool off their outer vibrational turning point before final bond-graph classification.
    let final_offset = at_approach - axis * protocol.retract_distance_angstrom;
    let settle_steps = substeps.min(10);
    for _ in 0..settle_steps {
        for i in 0..n_atoms {
            if fixed_mask.get(i).copied().unwrap_or(false) {
                continue;
            }
            let inv_m = EV_A_AMU_TO_A_FS2 / masses[i];
            let v = velocities[i] * 0.25 + cur_forces[i] * (dt_fs * inv_m);
            let mut dr = v * dt_fs;
            let len = dr.length();
            if len > 0.06 {
                dr *= 0.06 / len;
            }
            cur_positions[i] += dr;
            velocities[i] = v;
        }
        let (e_s, f_s, _, step_ood) =
            eval_total(&cur_positions, final_offset, &mut reported_model)?;
        cur_energy = e_s;
        cur_forces = f_s;
        if let Some(ref s_ood) = step_ood {
            if let Some(ref mut acc) = ood_report {
                acc.merge(s_ood);
            } else {
                ood_report = Some(s_ood.clone());
            }
        }
    }
    raw_frames.push((total_steps as u64, Some(cur_energy), cur_positions.clone()));

    let traj = Trajectory::from_frames(format!("{backend_label} ({reported_model})"), raw_frames)?;
    Ok(finalize_reactive_report(
        backend_label,
        &reported_model,
        subbox,
        calibration.clone(),
        traj,
        peak_tip_force_nn,
        Vec::new(),
        None,
        ood_report,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finalize_reactive_report(
    backend_name: &str,
    model_name: &str,
    subbox: &CarvedSubbox,
    calibration: BoundarySpringCalibration,
    trajectory: Trajectory,
    peak_tip_force_nn: f64,
    thermo_samples: Vec<ThermoSample>,
    output_dir: Option<PathBuf>,
    ood_report: Option<ReactiveOodSummary>,
) -> ReactiveRunReport {
    let elements: Vec<Element> = subbox.assembly.atoms.iter().map(|a| a.element).collect();
    let frame_bond_diffs = trajectory.analyze_dynamic_bonds(&elements, DEFAULT_DYNAMIC_BOND_SCALE);
    let initial_bond_count = frame_bond_diffs.first().map_or(0, |d| d.reference_bonds);
    let final_diff = frame_bond_diffs.last().cloned().unwrap_or_default();
    let peak_bond_changes = frame_bond_diffs
        .iter()
        .map(|d| d.formed.len() + d.broken.len())
        .max()
        .unwrap_or(0);

    let initial_energy_ev = trajectory
        .frames
        .first()
        .and_then(|f| f.energy_ev)
        .or_else(|| thermo_samples.first().map(|s| s.pe_ev));
    let final_energy_ev = trajectory
        .frames
        .last()
        .and_then(|f| f.energy_ev)
        .or_else(|| thermo_samples.last().map(|s| s.pe_ev));

    ReactiveRunReport {
        backend_name: backend_name.to_string(),
        model_name: model_name.to_string(),
        calibration,
        trajectory,
        frame_bond_diffs,
        initial_bond_count,
        final_bond_count: final_diff.total_bonds,
        bonds_formed_final: final_diff.formed,
        bonds_broken_final: final_diff.broken,
        peak_bond_changes,
        peak_tip_force_nn,
        initial_energy_ev,
        final_energy_ev,
        thermo_samples,
        output_dir,
        ood_report,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn estimate_peak_tip_force_nn(
    subbox: &CarvedSubbox,
    calibration: &BoundarySpringCalibration,
    protocol: &ReactiveDriveProtocol,
    traj: &Trajectory,
) -> f64 {
    let coupled = subbox.indices_with_role(SubboxRole::SpringCoupled);
    if coupled.is_empty() || traj.frames.is_empty() {
        return 0.0;
    }
    let Some(ref0) = traj.frames.first().map(|f| &f.positions) else {
        return 0.0;
    };
    let axis = protocol.approach_axis.normalize_or(-DVec3::Z);
    let s1 = protocol.approach_steps as u64;
    let s2 = s1 + protocol.dwell_steps as u64;
    let s3 = s2 + protocol.retract_steps as u64;

    let mut peak_nn = 0.0_f64;
    for frame in &traj.frames {
        let drive = if frame.step <= s1 && s1 > 0 {
            axis * (protocol.approach_distance_angstrom * (frame.step as f64 / s1 as f64))
        } else if frame.step <= s2 {
            axis * protocol.approach_distance_angstrom
        } else if s3 > s2 {
            let u = ((frame.step - s2) as f64 / (s3 - s2) as f64).clamp(0.0, 1.0);
            axis * (protocol.approach_distance_angstrom - protocol.retract_distance_angstrom * u)
        } else {
            DVec3::ZERO
        };

        let mut net_f = DVec3::ZERO;
        for &idx in &coupled {
            let (Some(&r0), Some(&r)) = (ref0.get(idx), frame.positions.get(idx)) else {
                continue;
            };
            let disp = r - (r0 + drive);
            net_f.x -= calibration.per_atom_k_xyz_ev_a2[0] * disp.x;
            net_f.y -= calibration.per_atom_k_xyz_ev_a2[1] * disp.y;
            net_f.z -= calibration.per_atom_k_xyz_ev_a2[2] * disp.z;
        }
        peak_nn = peak_nn.max(net_f.length() * EV_PER_A_TO_NN);
    }
    peak_nn
}

/// Computes dynamic bond evolution across all frames of `traj` against frame 0.
#[must_use]
pub fn analyze_trajectory_bond_evolution(
    traj: &Trajectory,
    elements: &[Element],
    bond_scale: f64,
) -> Vec<BondDiff> {
    let Some(first) = traj.frames.first() else {
        return Vec::new();
    };
    let ref_bonds = infer_dynamic_bonds(elements, &first.positions, bond_scale);
    traj.frames
        .iter()
        .map(|f| {
            let cur = infer_dynamic_bonds(elements, &f.positions, bond_scale);
            diff_dynamic_bonds(&ref_bonds, &cur)
        })
        .collect()
}

fn compact_id_ranges(ids: &[usize]) -> String {
    let mut ranges: Vec<String> = Vec::new();
    let mut idx = 0usize;
    while idx < ids.len() {
        let start = ids.get(idx).copied().unwrap_or(1);
        let mut end = start;
        while idx + 1 < ids.len() && ids.get(idx + 1).copied() == Some(end + 1) {
            idx += 1;
            end += 1;
        }
        if start == end {
            ranges.push(format!("{start}"));
        } else {
            ranges.push(format!("{start}:{end}"));
        }
        idx += 1;
    }
    ranges.join(" ")
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::stewart_ik::{StewartGeometry, StewartPose, solve_stewart_mechanics};
    use eutactic_core::{Assembly, Atom, Hybridization, PartMeta};

    #[test]
    fn calibrated_6x6_spring_wrench_reproduces_stewart_tensor_to_machine_precision() {
        let geom = StewartGeometry::symmetric_hexapod(52.0, 36.0, 66.0, 18.0, 10, 5, 16.0);
        let mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);

        // Build a synthetic 8-atom cubic shank cluster around tool_tip_reference.
        let mut asm = Assembly::new("Shank Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Tip".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        let mut roles = Vec::new();
        let mut src = Vec::new();
        for &sx in &[-2.0, 2.0] {
            for &sy in &[-2.0, 2.0] {
                for &sz in &[-2.0, 2.0] {
                    let id = u32::try_from(asm.atoms.len() + 1).expect("id");
                    asm.atoms.push(Atom::new(
                        [sx, sy, sz],
                        Element::C,
                        Hybridization::Sp3,
                        0,
                        id,
                    ));
                    roles.push(SubboxRole::SpringCoupled);
                    src.push(Some(asm.atoms.len() - 1));
                }
            }
        }
        let subbox = CarvedSubbox {
            assembly: asm,
            roles,
            source_atom_indices: src,
            severed_bonds_capped: 0,
            active_count: 0,
            spring_coupled_count: 8,
            boundary_fixed_count: 0,
            cap_hydrogen_count: 0,
            center: DVec3::ZERO,
            tool_tip_reference: DVec3::ZERO,
        };

        let cal = BoundarySpringCalibration::from_stiffness_6x6(&subbox, mech.stiffness_6x6);
        // Verify translational sum matches K_xyz identically.
        for axis in 0..3 {
            let sum_npm = cal.per_atom_k_xyz_npm[axis] * 8.0;
            assert!((sum_npm - mech.tip_stiffness_xyz_npm[axis]).abs() < 1e-11);
        }

        // Apply a small rigid translation + rotation and verify restoring total force & torque match -K_6x6 * q!
        let ref_pos = subbox.assembly.posed_positions();
        let du = DVec3::new(0.05, -0.03, 0.08); // Å
        let dtheta = DVec3::new(0.002, -0.001, 0.003); // rad
        let cur_pos: Vec<DVec3> = ref_pos.iter().map(|&r| r + du + dtheta.cross(r)).collect();
        let coupled: Vec<usize> = (0..8).collect();
        let (forces, _energy_ev, _f_tot) =
            cal.evaluate_6x6_spring_forces(&coupled, &ref_pos, &cur_pos, DVec3::ZERO);

        let mut sum_f_n = DVec3::ZERO;
        let mut sum_tau_nm = DVec3::ZERO;
        for (idx, f_ev_a) in forces {
            let f_n = f_ev_a * 1.602_176_634e-9;
            sum_f_n += f_n;
            sum_tau_nm += (ref_pos[idx] * 1e-10).cross(f_n);
        }

        let q = [
            du.x * 1e-10,
            du.y * 1e-10,
            du.z * 1e-10,
            dtheta.x,
            dtheta.y,
            dtheta.z,
        ];
        let mut expected = [0.0_f64; 6];
        for (out, row) in expected.iter_mut().zip(&mech.stiffness_6x6) {
            for (cell, &qv) in row.iter().zip(&q) {
                *out -= cell * qv;
            }
        }
        assert!((sum_f_n.x - expected[0]).abs() < 1e-16);
        assert!((sum_f_n.y - expected[1]).abs() < 1e-16);
        assert!((sum_f_n.z - expected[2]).abs() < 1e-16);
        assert!((sum_tau_nm.x - expected[3]).abs() < 1e-24);
        assert!((sum_tau_nm.y - expected[4]).abs() < 1e-24);
        assert!((sum_tau_nm.z - expected[5]).abs() < 1e-24);
    }

    #[test]
    fn mlip_coupled_driver_detects_reactive_h_transfer_over_morse_potential() {
        // Minimal 3-atom collinear C_workpiece(fixed) - H(active) ... C_tip(spring-coupled)
        // driven through a reactive Morse evaluator where C_tip has a deeper radical well than C_workpiece.
        struct ReactiveMorseOracle;
        impl MlipEvaluator for ReactiveMorseOracle {
            fn model_label(&self) -> String {
                "reactive-morse-oracle".to_string()
            }
            fn evaluate(
                &self,
                req: &MlipEvaluateRequest,
            ) -> Result<crate::MlipEvaluateResponse, MlipError> {
                let p: Vec<DVec3> = req
                    .positions_angstrom
                    .iter()
                    .map(|c| DVec3::new(c[0], c[1], c[2]))
                    .collect();
                let mut f = vec![DVec3::ZERO; p.len()];
                let mut e = 0.0;
                // Pair (0,1): C_workpiece-H (D=3.6 eV, r0=1.09 Å, alpha=1.8)
                // Pair (2,1): C_tip_radical-H (D=4.8 eV, r0=1.09 Å, alpha=1.8 -> favors abstraction!)
                for &(c_idx, d_e) in &[(0usize, 3.6_f64), (2usize, 4.8_f64)] {
                    let r_vec = p[1] - p[c_idx];
                    let r = r_vec.length().max(0.2);
                    let u = r_vec / r;
                    let alpha = 1.8;
                    let r0 = 1.09;
                    let exp_term = (-alpha * (r - r0)).exp();
                    e += d_e * (1.0 - exp_term).powi(2) - d_e;
                    let de_dr = 2.0 * d_e * alpha * (1.0 - exp_term) * exp_term;
                    let force_on_h = -de_dr * u;
                    f[1] += force_on_h;
                    f[c_idx] -= force_on_h;
                }
                Ok(crate::MlipEvaluateResponse {
                    energy_ev: e,
                    forces_ev_per_angstrom: f.into_iter().map(|v| [v.x, v.y, v.z]).collect(),
                    model_name: Some("reactive-morse-oracle".to_string()),
                    stress_ev_per_a3: None,
                    ood_summary: None,
                })
            }
        }

        let mut asm = Assembly::new("Collinear H-Abstraction");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Workpiece".to_string(),
            material_summary: "C-H".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Radical Tip".to_string(),
            material_summary: "C*".to_string(),
            visible: true,
            frozen: false,
        });
        let mut a0 = Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1);
        a0.flags = eutactic_core::AtomFlags::FROZEN;
        let a1 = Atom::new([0.0, 0.0, 1.09], Element::H, Hybridization::Terminal, 0, 2);
        let a2 = Atom::new([0.0, 0.0, 3.60], Element::C, Hybridization::Sp3, 1, 3);
        asm.atoms = vec![a0, a1, a2];
        let subbox = CarvedSubbox {
            assembly: asm,
            roles: vec![
                SubboxRole::BoundaryFixed,
                SubboxRole::Active,
                SubboxRole::SpringCoupled,
            ],
            source_atom_indices: vec![Some(0), Some(1), Some(2)],
            severed_bonds_capped: 0,
            active_count: 1,
            spring_coupled_count: 1,
            boundary_fixed_count: 1,
            cap_hydrogen_count: 0,
            center: DVec3::new(0.0, 0.0, 1.8),
            tool_tip_reference: DVec3::new(0.0, 0.0, 3.60),
        };
        let geom = StewartGeometry::symmetric_hexapod(52.0, 36.0, 66.0, 18.0, 10, 5, 16.0);
        let mech = solve_stewart_mechanics(&geom, StewartPose::default(), 300.0);
        let cal = BoundarySpringCalibration::from_stiffness_6x6(&subbox, mech.stiffness_6x6);
        let proto = ReactiveDriveProtocol {
            approach_axis: -DVec3::Z,
            approach_distance_angstrom: 1.40,
            retract_distance_angstrom: 2.00,
            mlip_frames_per_stage: 5,
            mlip_relax_substeps: 16,
            ..ReactiveDriveProtocol::default()
        };

        let report = run_mlip_reactive_subbox(&subbox, &cal, &proto, &ReactiveMorseOracle)
            .expect("mlip run");
        assert_eq!(report.initial_bond_count, 1);
        assert_eq!(report.bonds_broken_final, vec![(0, 1)]);
        assert_eq!(report.bonds_formed_final, vec![(1, 2)]);
        assert!(report.peak_tip_force_nn > 0.0);
    }
}

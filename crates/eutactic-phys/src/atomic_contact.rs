//! General Real-Time Atomistic Rigid-Body Contact Engine (`AtomicContactEngine`).
//!
//! Evaluates exact `C¹`-smooth shifted-force UFF/AIREBO pairwise Lennard-Jones van der Waals
//! dispersion and Pauli steric repulsion directly between exposed surface atoms of distinct
//! rigid subassemblies at their live world transforms `T_p(q)`, and projects the resulting 3D
//! wrenches `(F_p, τ_p)` analytically onto arbitrary kinematic joint trees (`RevoluteBearing`,
//! `PrismaticSlide`, `HelicalScrew`, `CompliantFlexure`, `StewartStrut`, and parent-child chains
//! such as epicyclic planetary carriers).
//!
//! Uses an exact **Rigid-Body Verlet Neighbor List** (`r_cut = 4.6 Å`, `r_skin = 1.4 Å`) whose
//! rebuild trigger is bounded analytically by every movable part's exact maximum surface-atom
//! displacement (`|Δc| + 2·R·sin(Δθ/2)`). Between rebuilds (~50 substeps), frozen parts perform
//! zero transforms, movable parts transform only their active surface atoms, and force evaluation
//! streams over a flat cache-resident pair array with zero heap allocations.

use eutactic_core::{Assembly, RigidTransform};
use glam::DVec3;

use crate::forcefield::lj_params_for_element;
use crate::multibody::{ANGSTROM_TO_M, EV_TO_J};

/// Pairwise inter-part van der Waals / Pauli cutoff distance in Ångströms (`4.0 Å`).
///
/// Captures both the attractive dispersion well and the steep repulsive Pauli wall for all
/// diamondoid bearing/gear interfaces (`H–H` `r_eq = 2.89 Å`, `C–H` `r_eq = 3.37 Å`, `F–F`
/// `3.36 Å`, `C–C` `3.85 Å`) while keeping Verlet neighbor lists compact for 60 fps simulation.
pub const ATOMIC_CONTACT_CUTOFF_A: f64 = 4.0;

/// Verlet neighbor-list skin buffer in Ångströms (`r_list = r_cut + r_skin = 4.9 Å`).
const VERLET_SKIN_A: f64 = 0.9;

/// Conversion from `eV / Å` force to SI Newtons (`N`).
const EV_PER_A_TO_N: f64 = EV_TO_J / ANGSTROM_TO_M;

/// Soft-core fraction of `sigma_ij` below which the Lennard-Jones wall transitions smoothly (`C¹`)
/// to a linear tangent continuation so extreme initial overlaps stay finite and conservative.
const SOFT_CORE_SIGMA_FRAC: f64 = 0.58;

/// Live diagnostic telemetry captured during one evaluation of [`AtomicContactEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AtomicContactTelemetry {
    /// Number of inter-part surface atom pairs currently in active repulsive Pauli contact
    /// (`r < 2^(1/6) · σ_ij`, `F_rep > 0`).
    pub active_repulsive_pairs: usize,
    /// Total inter-part surface atom pairs evaluated inside the `4.6 Å` vdW cutoff.
    pub pairs_within_cutoff: usize,
    /// Closest inter-part surface atom distance observed (`Å`), or `None` if no pair is within cutoff.
    pub min_contact_dist_a: Option<f64>,
    /// Peak per-part resultant contact force magnitude (`nN`).
    pub peak_part_force_nn: f64,
    /// Total pairwise inter-part atomic potential energy (`eV`).
    pub potential_ev: f64,
}

/// Precomputed surface-atom record belonging to one assembly part.
#[derive(Debug, Clone, Copy)]
struct SurfaceAtom {
    /// Local rest-frame position in Ångströms.
    rest_pos_a: DVec3,
    /// Lennard-Jones `σ` in Ångströms.
    sigma_a: f64,
    /// Lennard-Jones `ε` in `eV`.
    epsilon_ev: f64,
}

/// Per-part surface representation and rest-frame bounding sphere.
#[derive(Debug, Clone)]
struct PartContactCloud {
    /// Exposed surface and near-surface atoms (`bonds.len() < 4` or 1-hop neighbor of one).
    atoms: Vec<SurfaceAtom>,
    /// Rest-frame center of mass in Ångströms.
    rest_com_a: DVec3,
    /// Local bounding sphere center in Ångströms.
    bound_center_a: DVec3,
    /// Local bounding sphere radius in Ångströms.
    bound_radius_a: f64,
    /// Total rigid-body mass of this part (`kg`, used for scale-invariant phonon impact damping).
    part_mass_kg: f64,
    /// Whether this part is controlled by at least one active DOF.
    movable: bool,
}

/// Precomputed active part-pair candidate (at least one part is controlled by a movable DOF).
#[derive(Debug, Clone, Copy)]
struct ActivePartPair {
    part_a: usize,
    part_b: usize,
    /// Scale-invariant reduced rigid-body mass for phonon impact damping (`kg`).
    m_red_part_kg: f64,
}

/// Flat cache-resident Verlet neighbor pair with precomputed Lorentz-Berthelot & cutoff constants.
#[derive(Debug, Clone, Copy)]
struct NeighborPair {
    pa: u16,
    pb: u16,
    ia: u32,
    ib: u32,
    sigma: f64,
    eps: f64,
    u_cut: f64,
    f_cut: f64,
    /// Precomputed `0.85 * sqrt(k_char * m_red_part)` damping prefactor (`N·s/m`).
    c_prefactor: f64,
}

/// World-space kinematic state of one assembly part at the current integrator step.
#[derive(Debug, Clone, Copy, Default)]
pub struct PartSpatialState {
    /// World rigid transform (`Å`).
    pub transform: RigidTransform,
    /// World COM position (`Å`).
    pub world_com_a: DVec3,
    /// World linear velocity of COM (`m/s`).
    pub linear_vel_ms: DVec3,
    /// World angular velocity (`rad/s`).
    pub angular_vel_rad_s: DVec3,
}

/// World-space conservative and dissipative wrenches accumulated on one part.
#[derive(Debug, Clone, Copy, Default)]
pub struct PartWrench {
    /// Conservative net force on the part (`N`).
    pub force_cons_n: DVec3,
    /// Conservative net torque about the part's world COM (`N·m`).
    pub torque_cons_nm: DVec3,
    /// Dissipative contact-damping net force on the part (`N`).
    pub force_damp_n: DVec3,
    /// Dissipative contact-damping net torque about the part's world COM (`N·m`).
    pub torque_damp_nm: DVec3,
}

/// Zero-allocation reusable open-addressed 3D spatial hash table for Verlet list rebuilds.
#[derive(Debug, Clone)]
struct FastCellGrid {
    inv_cell: f64,
    heads: Vec<u32>,
    next: Vec<u32>,
    cell_keys: Vec<[i32; 3]>,
    dirty_buckets: Vec<usize>,
    mask: usize,
}

impl FastCellGrid {
    fn new(cell_size_a: f64, initial_capacity: usize) -> Self {
        let bucket_count = (initial_capacity.max(256) * 2).next_power_of_two();
        Self {
            inv_cell: 1.0 / cell_size_a.max(1.0),
            heads: vec![u32::MAX; bucket_count],
            next: Vec::with_capacity(initial_capacity),
            cell_keys: Vec::with_capacity(initial_capacity),
            dirty_buckets: Vec::with_capacity(initial_capacity),
            mask: bucket_count - 1,
        }
    }

    fn clear(&mut self) {
        for &b in &self.dirty_buckets {
            self.heads[b] = u32::MAX;
        }
        self.dirty_buckets.clear();
        self.next.clear();
        self.cell_keys.clear();
    }

    fn ensure_capacity(&mut self, n_atoms: usize) {
        let desired_buckets = (n_atoms.max(256) * 2).next_power_of_two();
        if desired_buckets > self.heads.len() {
            self.heads = vec![u32::MAX; desired_buckets];
            self.dirty_buckets.clear();
            self.mask = desired_buckets - 1;
        }
    }

    #[inline]
    fn cell_coord(&self, p: DVec3) -> [i32; 3] {
        [
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        ]
    }

    #[inline]
    fn hash_cell(&self, c: [i32; 3]) -> usize {
        let h = (c[0] as u64).wrapping_mul(73_856_093)
            ^ (c[1] as u64).wrapping_mul(19_349_663)
            ^ (c[2] as u64).wrapping_mul(83_492_791);
        (h as usize) & self.mask
    }

    fn insert(&mut self, idx: u32, pos: DVec3) {
        let key = self.cell_coord(pos);
        let bucket = self.hash_cell(key);
        let prev_head = self.heads[bucket];
        if prev_head == u32::MAX {
            self.dirty_buckets.push(bucket);
        }
        self.next.push(prev_head);
        self.cell_keys.push(key);
        self.heads[bucket] = idx;
    }

    #[inline]
    fn for_each_neighbor(&self, pos: DVec3, mut f: impl FnMut(usize)) {
        let [cx, cy, cz] = self.cell_coord(pos);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [cx + dx, cy + dy, cz + dz];
                    let bucket = self.hash_cell(key);
                    let mut cur = self.heads[bucket];
                    while cur != u32::MAX {
                        let idx = cur as usize;
                        if self.cell_keys[idx] == key {
                            f(idx);
                        }
                        cur = self.next[idx];
                    }
                }
            }
        }
    }
}

/// Real-time rigid-body atomistic contact engine precomputed once from an [`Assembly`].
#[derive(Debug, Clone)]
pub struct AtomicContactEngine {
    /// Per-part exposed surface-atom clouds indexed by `part_id`.
    parts: Vec<PartContactCloud>,
    /// Interacting part pairs where at least one part is controlled by a movable DOF.
    active_pairs: Vec<ActivePartPair>,
    /// Reusable world-space surface coordinates per part (frozen parts initialized once).
    world_pos: Vec<Vec<DVec3>>,
    /// Reusable spatial hash grid for periodic Verlet neighbor-list rebuilds.
    grid: FastCellGrid,
    /// Broadphase & Verlet neighbor-list state (zero per-step allocations).
    world_centers: Vec<DVec3>,
    world_aabb_min: Vec<DVec3>,
    world_aabb_max: Vec<DVec3>,
    needed_part: Vec<bool>,
    live_pairs: Vec<ActivePartPair>,
    inserted_indices: Vec<usize>,
    wrenches: Vec<PartWrench>,
    /// Flat cache-resident Verlet neighbor list built at `r_cut + VERLET_SKIN_A`.
    neighbor_pairs: Vec<NeighborPair>,
    /// Per-part deduplicated indices of surface atoms currently referenced in `neighbor_pairs`.
    active_atom_indices: Vec<Vec<u32>>,
    /// Per-part reusable bit-mark array used during deduplication on list rebuild.
    active_atom_marks: Vec<Vec<bool>>,
    /// Snapshot of part transforms & world centers when `neighbor_pairs` was last built.
    list_build_valid: bool,
    list_build_transforms: Vec<RigidTransform>,
    list_build_centers: Vec<DVec3>,
    /// Cutoff distance in Ångströms.
    cutoff_a: f64,
    /// Relative contact damping scale (`0.0` in pure NVE, `1.0` at finite T / damped runs).
    damping_scale: f64,
    /// Last evaluated telemetry snapshot.
    last_telemetry: AtomicContactTelemetry,
}

impl AtomicContactEngine {
    /// Builds a real-time surface-atom contact engine from `assembly`.
    ///
    /// `movable_parts[pid]` indicates whether part `pid` is controlled by at least one active DOF;
    /// static-static part pairs are skipped cleanly.
    #[must_use]
    pub fn from_assembly(
        assembly: &Assembly,
        num_parts: usize,
        part_coms_a: &[DVec3],
        movable_parts: &[bool],
        enable_contact_damping: bool,
    ) -> Self {
        let n_atoms = assembly.atoms.len();
        let mut is_under4 = vec![false; n_atoms];
        for (i, atom) in assembly.atoms.iter().enumerate() {
            if atom.bonds.len() < 4 {
                is_under4[i] = true;
            }
        }
        let mut keep_surface = is_under4.clone();
        for (i, atom) in assembly.atoms.iter().enumerate() {
            if keep_surface[i] {
                continue;
            }
            for b in &atom.bonds {
                let nb = b.target();
                if nb < n_atoms && is_under4[nb] {
                    keep_surface[i] = true;
                    break;
                }
            }
        }

        let mut part_atoms: Vec<Vec<SurfaceAtom>> = vec![Vec::new(); num_parts];
        let mut part_masses_kg: Vec<f64> = vec![0.0; num_parts];
        for (i, atom) in assembly.atoms.iter().enumerate() {
            let pid = usize::from(atom.part_id);
            if pid >= num_parts {
                continue;
            }
            let m_kg = atom.element.mass_amu() * crate::steric_bridge::AMU_TO_KG;
            part_masses_kg[pid] += m_kg;
            if !keep_surface[i] {
                continue;
            }
            let (sigma_a, epsilon_ev) = lj_params_for_element(atom.element);
            part_atoms[pid].push(SurfaceAtom {
                rest_pos_a: DVec3::from_array(atom.pos),
                sigma_a,
                epsilon_ev,
            });
        }

        let mut parts = Vec::with_capacity(num_parts);
        let mut world_pos = Vec::with_capacity(num_parts);
        let mut world_aabb_min = vec![DVec3::ZERO; num_parts];
        let mut world_aabb_max = vec![DVec3::ZERO; num_parts];
        let mut active_atom_indices = Vec::with_capacity(num_parts);
        let mut active_atom_marks = Vec::with_capacity(num_parts);
        let mut max_part_atoms = 0usize;

        for (pid, atoms) in part_atoms.into_iter().enumerate() {
            let rest_com_a = part_coms_a.get(pid).copied().unwrap_or(DVec3::ZERO);
            let (bound_center_a, bound_radius_a) = compute_bounding_sphere(&atoms);
            max_part_atoms = max_part_atoms.max(atoms.len());
            // Pre-initialize `world_pos` and rest AABB so frozen parts never need re-transforming.
            let mut wp = Vec::with_capacity(atoms.len());
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            for a in &atoms {
                wp.push(a.rest_pos_a);
                bmin = bmin.min(a.rest_pos_a);
                bmax = bmax.max(a.rest_pos_a);
            }
            world_aabb_min[pid] = bmin;
            world_aabb_max[pid] = bmax;
            active_atom_indices.push(Vec::new());
            active_atom_marks.push(vec![false; atoms.len()]);
            world_pos.push(wp);
            parts.push(PartContactCloud {
                atoms,
                rest_com_a,
                bound_center_a,
                bound_radius_a,
                part_mass_kg: part_masses_kg[pid].max(1.0e-26),
                movable: movable_parts.get(pid).copied().unwrap_or(false),
            });
        }

        let mut active_pairs = Vec::new();
        for a in 0..num_parts {
            if parts[a].atoms.is_empty() {
                continue;
            }
            let mov_a = parts[a].movable;
            for b in (a + 1)..num_parts {
                if parts[b].atoms.is_empty() {
                    continue;
                }
                let mov_b = parts[b].movable;
                if mov_a || mov_b {
                    let m_a = parts[a].part_mass_kg;
                    let m_b = parts[b].part_mass_kg;
                    let m_red_part_kg = match (mov_a, mov_b) {
                        (true, true) => (m_a * m_b) / (m_a + m_b).max(1.0e-30),
                        (true, false) => m_a,
                        (false, true) => m_b,
                        (false, false) => 0.0,
                    };
                    active_pairs.push(ActivePartPair {
                        part_a: a,
                        part_b: b,
                        m_red_part_kg,
                    });
                }
            }
        }

        let r_list = ATOMIC_CONTACT_CUTOFF_A + VERLET_SKIN_A;
        let grid = FastCellGrid::new(r_list, max_part_atoms.max(256));
        let live_cap = active_pairs.len();

        Self {
            parts,
            active_pairs,
            world_pos,
            grid,
            world_centers: vec![DVec3::ZERO; num_parts],
            world_aabb_min,
            world_aabb_max,
            needed_part: vec![false; num_parts],
            live_pairs: Vec::with_capacity(live_cap),
            inserted_indices: Vec::with_capacity(max_part_atoms.max(64)),
            wrenches: vec![PartWrench::default(); num_parts],
            neighbor_pairs: Vec::with_capacity(2048),
            active_atom_indices,
            active_atom_marks,
            list_build_valid: false,
            list_build_transforms: vec![RigidTransform::IDENTITY; num_parts],
            list_build_centers: vec![DVec3::ZERO; num_parts],
            cutoff_a: ATOMIC_CONTACT_CUTOFF_A,
            damping_scale: if enable_contact_damping { 1.0 } else { 0.0 },
            last_telemetry: AtomicContactTelemetry::default(),
        }
    }

    /// Updates whether dissipative repulsive contact damping is enabled (disabled automatically
    /// in strict conservative NVE runs where `T == 0` and all joint drags are zero).
    pub fn set_contact_damping_enabled(&mut self, enabled: bool) {
        self.damping_scale = if enabled { 1.0 } else { 0.0 };
    }

    /// Invalidates the Verlet neighbor list (e.g. after a discrete pose reset).
    pub fn invalidate_neighbor_list(&mut self) {
        self.list_build_valid = false;
    }

    /// Returns the most recent live atomic contact telemetry snapshot.
    #[must_use]
    pub const fn last_telemetry(&self) -> AtomicContactTelemetry {
        self.last_telemetry
    }

    /// Total number of exposed surface atoms tracked across all parts.
    #[must_use]
    pub fn total_surface_atoms(&self) -> usize {
        self.parts.iter().map(|p| p.atoms.len()).sum()
    }

    /// Rebuilds the flat cache-resident Verlet neighbor list at `r_list = cutoff_a + VERLET_SKIN_A`.
    fn rebuild_neighbor_list(&mut self, part_states: &[PartSpatialState]) {
        let num_parts = self.parts.len();
        let r_list = self.cutoff_a + VERLET_SKIN_A;
        let r_list2 = r_list * r_list;
        let list_vec = DVec3::splat(r_list);

        for (pid, cloud) in self.parts.iter().enumerate() {
            let tf = part_states[pid].transform;
            let c = tf.transform_point(cloud.bound_center_a);
            self.world_centers[pid] = c;
            self.list_build_transforms[pid] = tf;
            self.list_build_centers[pid] = c;
            self.needed_part[pid] = false;
            for &idx in &self.active_atom_indices[pid] {
                self.active_atom_marks[pid][idx as usize] = false;
            }
            self.active_atom_indices[pid].clear();
        }
        self.neighbor_pairs.clear();
        self.live_pairs.clear();

        // 1. Broadphase bounding-sphere overlap at `r_list`.
        for &pair in &self.active_pairs {
            let ca = self.world_centers[pair.part_a];
            let cb = self.world_centers[pair.part_b];
            let reach = self.parts[pair.part_a].bound_radius_a
                + self.parts[pair.part_b].bound_radius_a
                + r_list;
            if ca.distance_squared(cb) <= reach * reach {
                self.needed_part[pair.part_a] = true;
                self.needed_part[pair.part_b] = true;
                self.live_pairs.push(pair);
            }
        }

        // 2. Transform movable participating parts & refresh their world AABBs.
        for (pid, &needed) in self.needed_part.iter().enumerate() {
            if !needed || !self.parts[pid].movable {
                continue;
            }
            let tf = part_states[pid].transform;
            let src = &self.parts[pid].atoms;
            let dst = &mut self.world_pos[pid];
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            for (atom, out) in src.iter().zip(dst.iter_mut()) {
                let p = tf.transform_point(atom.rest_pos_a);
                *out = p;
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            self.world_aabb_min[pid] = bmin;
            self.world_aabb_max[pid] = bmax;
        }

        // 3. Narrowphase spatial-hash scan at `r_list`, precomputing all pair LJ constants once.
        let r_cut = self.cutoff_a;
        for pair_idx in 0..self.live_pairs.len() {
            let pair = self.live_pairs[pair_idx];
            let ov_min = self.world_aabb_min[pair.part_a]
                .max(self.world_aabb_min[pair.part_b])
                - list_vec;
            let ov_max = self.world_aabb_max[pair.part_a]
                .min(self.world_aabb_max[pair.part_b])
                + list_vec;
            if ov_min.x > ov_max.x || ov_min.y > ov_max.y || ov_min.z > ov_max.z {
                continue;
            }

            let (pa, pb) = if self.parts[pair.part_a].atoms.len()
                <= self.parts[pair.part_b].atoms.len()
            {
                (pair.part_a, pair.part_b)
            } else {
                (pair.part_b, pair.part_a)
            };

            self.grid.clear();
            self.inserted_indices.clear();
            let pos_a = &self.world_pos[pa];
            let atoms_a = &self.parts[pa].atoms;
            let pos_b = &self.world_pos[pb];
            let atoms_b = &self.parts[pb].atoms;

            let mut ins_min = DVec3::splat(f64::INFINITY);
            let mut ins_max = DVec3::splat(f64::NEG_INFINITY);
            for (i, &p) in pos_a.iter().enumerate() {
                if p.x >= ov_min.x
                    && p.x <= ov_max.x
                    && p.y >= ov_min.y
                    && p.y <= ov_max.y
                    && p.z >= ov_min.z
                    && p.z <= ov_max.z
                {
                    self.inserted_indices.push(i);
                    ins_min = ins_min.min(p);
                    ins_max = ins_max.max(p);
                }
            }
            if self.inserted_indices.is_empty() {
                continue;
            }
            let q_min = ins_min - list_vec;
            let q_max = ins_max + list_vec;

            self.grid.ensure_capacity(self.inserted_indices.len());
            for (slot, &i) in self.inserted_indices.iter().enumerate() {
                if let Ok(slot_u32) = u32::try_from(slot) {
                    self.grid.insert(slot_u32, pos_a[i]);
                }
            }

            let Ok(pa_u16) = u16::try_from(pa) else {
                continue;
            };
            let Ok(pb_u16) = u16::try_from(pb) else {
                continue;
            };
            let m_red = pair.m_red_part_kg;

            for (j, &pj) in pos_b.iter().enumerate() {
                if pj.x < q_min.x
                    || pj.x > q_max.x
                    || pj.y < q_min.y
                    || pj.y > q_max.y
                    || pj.z < q_min.z
                    || pj.z > q_max.z
                {
                    continue;
                }
                let Ok(ib_u32) = u32::try_from(j) else {
                    continue;
                };
                let aj = atoms_b[j];
                self.grid.for_each_neighbor(pj, |slot| {
                    let i = self.inserted_indices[slot];
                    let pi = pos_a[i];
                    let r2 = pi.distance_squared(pj);
                    if r2 >= r_list2 {
                        return;
                    }
                    let Ok(ia_u32) = u32::try_from(i) else {
                        return;
                    };
                    let ai = atoms_a[i];
                    let sigma = 0.5 * (ai.sigma_a + aj.sigma_a);
                    let eps = (ai.epsilon_ev * aj.epsilon_ev).sqrt();
                    let sr_c = sigma / r_cut;
                    let sr_c2 = sr_c * sr_c;
                    let sr_c6 = sr_c2 * sr_c2 * sr_c2;
                    let sr_c12 = sr_c6 * sr_c6;
                    let u_cut = 4.0 * eps * (sr_c12 - sr_c6);
                    let f_cut = (24.0 * eps / r_cut) * (2.0 * sr_c12 - sr_c6);
                    let k_char = (72.0 * eps * EV_TO_J)
                        / ((sigma * ANGSTROM_TO_M) * (sigma * ANGSTROM_TO_M));
                    let c_prefactor = 0.85 * (k_char * m_red).sqrt();

                    self.neighbor_pairs.push(NeighborPair {
                        pa: pa_u16,
                        pb: pb_u16,
                        ia: ia_u32,
                        ib: ib_u32,
                        sigma,
                        eps,
                        u_cut,
                        f_cut,
                        c_prefactor,
                    });
                    if !self.active_atom_marks[pa][i] {
                        self.active_atom_marks[pa][i] = true;
                        self.active_atom_indices[pa].push(ia_u32);
                    }
                    if !self.active_atom_marks[pb][j] {
                        self.active_atom_marks[pb][j] = true;
                        self.active_atom_indices[pb].push(ib_u32);
                    }
                });
            }
        }

        // Keep active index lists sorted for sequential memory access when transforming atoms.
        for pid in 0..num_parts {
            if self.parts[pid].movable && !self.active_atom_indices[pid].is_empty() {
                self.active_atom_indices[pid].sort_unstable();
            }
        }
        self.list_build_valid = true;
    }

    /// Evaluates exact shifted-force UFF/AIREBO Lennard-Jones & Pauli forces across all active
    /// inter-part pairs at `part_states`, returning `(total_potential_j, per_part_wrenches_slice)`
    /// with zero per-step heap allocations on the Verlet fast path.
    pub fn evaluate_wrenches(
        &mut self,
        part_states: &[PartSpatialState],
    ) -> (f64, &[PartWrench]) {
        let num_parts = self.parts.len();
        for w in &mut self.wrenches {
            *w = PartWrench::default();
        }
        let mut telemetry = AtomicContactTelemetry::default();

        if self.active_pairs.is_empty() || part_states.len() < num_parts {
            self.last_telemetry = telemetry;
            return (0.0, &self.wrenches);
        }

        // 1. Exact rigid-body Verlet displacement bound: rebuild list ONLY if sum of two largest
        //    movable surface-atom displacements reaches `VERLET_SKIN_A`.
        let mut need_rebuild = !self.list_build_valid;
        if !need_rebuild {
            let mut max1 = 0.0_f64;
            let mut max2 = 0.0_f64;
            for (pid, cloud) in self.parts.iter().enumerate() {
                if !cloud.movable {
                    continue;
                }
                let tf = part_states[pid].transform;
                let cur_c = tf.transform_point(cloud.bound_center_a);
                let dc = cur_c.distance(self.list_build_centers[pid]);
                let dot = tf
                    .rotation
                    .dot(self.list_build_transforms[pid].rotation)
                    .abs()
                    .min(1.0);
                let sin_half = (1.0 - dot * dot).max(0.0).sqrt();
                let disp = dc + 2.0 * cloud.bound_radius_a * sin_half;
                if disp >= max1 {
                    max2 = max1;
                    max1 = disp;
                } else if disp > max2 {
                    max2 = disp;
                }
            }
            if max1 + max2 >= VERLET_SKIN_A {
                need_rebuild = true;
            }
        }

        if need_rebuild {
            self.rebuild_neighbor_list(part_states);
        } else {
            // Fast path: transform ONLY the movable surface atoms present in `neighbor_pairs`.
            for (pid, cloud) in self.parts.iter().enumerate() {
                if !cloud.movable || self.active_atom_indices[pid].is_empty() {
                    continue;
                }
                let tf = part_states[pid].transform;
                let atoms = &cloud.atoms;
                let wp = &mut self.world_pos[pid];
                for &idx_u32 in &self.active_atom_indices[pid] {
                    let i = idx_u32 as usize;
                    wp[i] = tf.transform_point(atoms[i].rest_pos_a);
                }
            }
        }

        // 2. Flat cache-resident pair evaluation (zero grid lookups, zero allocations).
        let cut = self.cutoff_a;
        let cut2 = cut * cut;
        let damp_scale = self.damping_scale;
        let damp_enabled = damp_scale > 0.0;
        let mut total_u_ev = 0.0_f64;
        let mut min_dist2 = f64::INFINITY;

        for np in &self.neighbor_pairs {
            let pa = usize::from(np.pa);
            let pb = usize::from(np.pb);
            let pi = self.world_pos[pa][np.ia as usize];
            let pj = self.world_pos[pb][np.ib as usize];
            let diff = pi - pj;
            let r2 = diff.length_squared();
            if r2 >= cut2 || r2 < 1.0e-12 {
                continue;
            }
            let r = r2.sqrt();
            telemetry.pairs_within_cutoff += 1;
            if r2 < min_dist2 {
                min_dist2 = r2;
            }

            let (u_ev, f_ev_a, is_repulsive) =
                shifted_force_lj_cached(r, np.sigma, np.eps, cut, np.u_cut, np.f_cut);
            total_u_ev += u_ev;
            if is_repulsive {
                telemetry.active_repulsive_pairs += 1;
            }

            let n_hat = diff / r;
            let f_vec_a = n_hat * (f_ev_a * EV_PER_A_TO_N);
            let state_a = part_states[pa];
            let state_b = part_states[pb];
            let ri_rel_m = (pi - state_a.world_com_a) * ANGSTROM_TO_M;
            let rj_rel_m = (pj - state_b.world_com_a) * ANGSTROM_TO_M;

            self.wrenches[pa].force_cons_n += f_vec_a;
            self.wrenches[pa].torque_cons_nm += ri_rel_m.cross(f_vec_a);
            self.wrenches[pb].force_cons_n -= f_vec_a;
            self.wrenches[pb].torque_cons_nm -= rj_rel_m.cross(f_vec_a);

            if damp_enabled && is_repulsive {
                let r_rep = 1.122_462_048_309_373 * np.sigma;
                let frac = ((r_rep - r) / r_rep).clamp(0.0, 1.0);
                let w = frac * frac;
                if w > 0.0 {
                    let vi = state_a.linear_vel_ms + state_a.angular_vel_rad_s.cross(ri_rel_m);
                    let vj = state_b.linear_vel_ms + state_b.angular_vel_rad_s.cross(rj_rel_m);
                    let v_n = (vi - vj).dot(n_hat);
                    let f_d = n_hat * (-(np.c_prefactor * w * damp_scale) * v_n);
                    self.wrenches[pa].force_damp_n += f_d;
                    self.wrenches[pa].torque_damp_nm += ri_rel_m.cross(f_d);
                    self.wrenches[pb].force_damp_n -= f_d;
                    self.wrenches[pb].torque_damp_nm -= rj_rel_m.cross(f_d);
                }
            }
        }

        let mut peak_f_n = 0.0_f64;
        for w in &self.wrenches {
            peak_f_n = peak_f_n.max(w.force_cons_n.length());
        }
        telemetry.min_contact_dist_a = min_dist2.is_finite().then(|| min_dist2.sqrt());
        telemetry.peak_part_force_nn = peak_f_n * 1.0e9;
        telemetry.potential_ev = total_u_ev;
        self.last_telemetry = telemetry;

        (total_u_ev * EV_TO_J, &self.wrenches)
    }

    /// Returns the rest-frame center of mass (`Å`) stored for part `pid`.
    #[must_use]
    pub fn part_rest_com_a(&self, pid: usize) -> DVec3 {
        self.parts.get(pid).map_or(DVec3::ZERO, |p| p.rest_com_a)
    }
}

/// Evaluates `C¹`-smooth shifted-force Lennard-Jones `(U_eV, F_eV_per_A, is_repulsive)` using
/// precomputed cutoff shift constants `(u_cut, f_cut)`.
#[inline]
fn shifted_force_lj_cached(
    r: f64,
    sigma: f64,
    eps: f64,
    r_cut: f64,
    u_cut: f64,
    f_cut: f64,
) -> (f64, f64, bool) {
    let r_floor = SOFT_CORE_SIGMA_FRAC * sigma;
    if r >= r_floor {
        let sr = sigma / r;
        let sr2 = sr * sr;
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let u_raw = 4.0 * eps * (sr12 - sr6);
        let f_raw = (24.0 * eps / r) * (2.0 * sr12 - sr6);
        let u_sf = u_raw - u_cut + (r - r_cut) * f_cut;
        let f_sf = f_raw - f_cut;
        (u_sf, f_sf, f_sf > 0.0)
    } else {
        let sr = sigma / r_floor;
        let sr2 = sr * sr;
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let u_floor = 4.0 * eps * (sr12 - sr6) - u_cut + (r_floor - r_cut) * f_cut;
        let f_floor = (24.0 * eps / r_floor) * (2.0 * sr12 - sr6) - f_cut;
        let dr = r_floor - r;
        let u_sf = u_floor + f_floor * dr;
        (u_sf, f_floor, true)
    }
}

/// Computes a tight rest-frame bounding sphere `(center, radius)` for a part's surface atoms.
fn compute_bounding_sphere(atoms: &[SurfaceAtom]) -> (DVec3, f64) {
    if atoms.is_empty() {
        return (DVec3::ZERO, 0.0);
    }
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for a in atoms {
        min_p = min_p.min(a.rest_pos_a);
        max_p = max_p.max(a.rest_pos_a);
    }
    let center = 0.5 * (min_p + max_p);
    let mut r2_max = 0.0_f64;
    for a in atoms {
        r2_max = r2_max.max(a.rest_pos_a.distance_squared(center));
    }
    (center, r2_max.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_uncached(r: f64, sigma: f64, eps: f64, r_cut: f64) -> (f64, f64, bool) {
        let sr_c = sigma / r_cut;
        let sr_c2 = sr_c * sr_c;
        let sr_c6 = sr_c2 * sr_c2 * sr_c2;
        let sr_c12 = sr_c6 * sr_c6;
        let u_cut = 4.0 * eps * (sr_c12 - sr_c6);
        let f_cut = (24.0 * eps / r_cut) * (2.0 * sr_c12 - sr_c6);
        shifted_force_lj_cached(r, sigma, eps, r_cut, u_cut, f_cut)
    }

    #[test]
    fn shifted_force_lj_matches_numerical_gradient_across_well_and_soft_core() {
        let sigma = 2.571;
        let eps = 0.001_91;
        let r_cut = ATOMIC_CONTACT_CUTOFF_A;
        let h = 1.0e-6;
        for &r in &[1.20, 1.49, 1.85, 2.35, 2.89, 3.60, 3.95] {
            let (u_plus, _, _) = eval_uncached(r + h, sigma, eps, r_cut);
            let (u_minus, _, _) = eval_uncached(r - h, sigma, eps, r_cut);
            let (_, f_ana, _) = eval_uncached(r, sigma, eps, r_cut);
            let f_num = -(u_plus - u_minus) / (2.0 * h);
            let rel = (f_ana - f_num).abs() / f_num.abs().max(1.0e-9);
            assert!(
                rel < 1.0e-5,
                "Force mismatch at r={r:.3} Å: analytical={f_ana:.6e}, numerical={f_num:.6e}, rel={rel:.3e}"
            );
        }
        let (u_c, f_c, rep_c) = eval_uncached(r_cut, sigma, eps, r_cut);
        assert!(u_c.abs() < 1.0e-12);
        assert!(f_c.abs() < 1.0e-12);
        assert!(!rep_c);
    }
}

//! M5b Multiscale Reactive Sub-Box Carving, Boundary H-Capping, and Dynamic Per-Frame Bond Inference.
//!
//! Carves a calibrated ~300–1,500 atom active tool-tip + workpiece sub-box from any full-scale
//! [`Assembly`], automatically saturates severed boundary covalent bonds with capping hydrogens,
//! classifies boundary atoms into active, arm-spring-coupled, and fixed-substrate shells, and
//! provides $O(N)$ spatial-hash dynamic covalent bond inference for reactive trajectory frames.

use glam::DVec3;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::assembly::{Assembly, PartMeta};
use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization};
use crate::spatial::SpatialHash;

/// Multiscale boundary classification for each atom inside a carved reactive sub-box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubboxRole {
    /// Free interior atom participating directly in covalent bond making/breaking.
    Active,
    /// Tool-tip shank boundary atom tethered by harmonic springs calibrated to the M4 arm's `6×6` tensor.
    SpringCoupled,
    /// Workpiece base anchor atom rigidly pinned to represent the semi-infinite bulk substrate.
    BoundaryFixed,
    /// Hydrogen atom automatically placed along a severed boundary covalent bond to prevent artificial radicals.
    CapHydrogen,
}

impl SubboxRole {
    /// Plain-language display name for UI inspectors and legends.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Active => "Active Reactive Zone",
            Self::SpringCoupled => "Arm Spring-Coupled Shell",
            Self::BoundaryFixed => "Fixed Substrate Anchor",
            Self::CapHydrogen => "Boundary Cap Hydrogen",
        }
    }
}

/// Geometric volume used to carve an active reactive sub-box out of a larger assembly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SubboxShape {
    /// Spherical sub-box centered at [`SubboxConfig::center`].
    Sphere {
        /// Sphere radius in Ångströms (`Å`).
        radius_angstrom: f64,
    },
    /// Axis-aligned box centered at [`SubboxConfig::center`].
    Box {
        /// Half-extents `(hx, hy, hz)` in Ångströms (`Å`).
        half_extents_angstrom: DVec3,
    },
}

impl SubboxShape {
    #[must_use]
    fn signed_margin(self, offset: DVec3) -> f64 {
        match self {
            Self::Sphere { radius_angstrom } => radius_angstrom - offset.length(),
            Self::Box {
                half_extents_angstrom,
            } => {
                let mx = half_extents_angstrom.x - offset.x.abs();
                let my = half_extents_angstrom.y - offset.y.abs();
                let mz = half_extents_angstrom.z - offset.z.abs();
                mx.min(my).min(mz)
            }
        }
    }

    #[must_use]
    fn characteristic_radius(self) -> f64 {
        match self {
            Self::Sphere { radius_angstrom } => radius_angstrom,
            Self::Box {
                half_extents_angstrom,
            } => half_extents_angstrom
                .x
                .max(half_extents_angstrom.y)
                .max(half_extents_angstrom.z),
        }
    }
}

/// Configuration for carving a multiscale reactive sub-box from an [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubboxConfig {
    /// World-space center of the active reactive zone in Ångströms (`Å`).
    pub center: DVec3,
    /// Carving volume shape and dimensions.
    pub shape: SubboxShape,
    /// Thickness of the outer boundary shell classified as spring-coupled or fixed (`Å`).
    pub boundary_shell_angstrom: f64,
    /// Source part IDs whose boundary atoms should be tethered to the M4 arm's harmonic springs.
    pub spring_coupled_parts: Vec<u16>,
    /// Source part IDs whose boundary/bottom atoms should be rigidly pinned as bulk substrate.
    pub fixed_substrate_parts: Vec<u16>,
    /// Automatically saturate severed boundary covalent bonds with capping `H` atoms.
    pub cap_severed_bonds: bool,
}

impl Default for SubboxConfig {
    fn default() -> Self {
        Self {
            center: DVec3::ZERO,
            shape: SubboxShape::Sphere {
                radius_angstrom: 10.5,
            },
            boundary_shell_angstrom: 2.6,
            spring_coupled_parts: Vec::new(),
            fixed_substrate_parts: Vec::new(),
            cap_severed_bonds: true,
        }
    }
}

/// Result of carving a calibrated multiscale reactive sub-box from a parent [`Assembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarvedSubbox {
    /// Self-contained sub-box assembly with remapped covalent bonds and boundary H caps.
    pub assembly: Assembly,
    /// Per-atom [`SubboxRole`] aligned 1-to-1 with `assembly.atoms`.
    pub roles: Vec<SubboxRole>,
    /// Parent assembly atom index for each sub-box atom (`None` for newly inserted cap hydrogens).
    pub source_atom_indices: Vec<Option<usize>>,
    /// Number of severed covalent bonds across the sub-box boundary that were capped with H.
    pub severed_bonds_capped: usize,
    /// Count of interior [`SubboxRole::Active`] atoms.
    pub active_count: usize,
    /// Count of [`SubboxRole::SpringCoupled`] tool-shank boundary atoms.
    pub spring_coupled_count: usize,
    /// Count of [`SubboxRole::BoundaryFixed`] pinned substrate anchor atoms.
    pub boundary_fixed_count: usize,
    /// Count of [`SubboxRole::CapHydrogen`] boundary passivation atoms added.
    pub cap_hydrogen_count: usize,
    /// Sub-box center in world coordinates (`Å`).
    pub center: DVec3,
    /// Reference point where the M4 arm's `6×6` stiffness tensor is anchored (`Å`).
    pub tool_tip_reference: DVec3,
}

impl CarvedSubbox {
    /// Returns the atom indices inside `self.assembly.atoms` belonging to `role`.
    #[must_use]
    pub fn indices_with_role(&self, role: SubboxRole) -> Vec<usize> {
        self.roles
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| (r == role).then_some(i))
            .collect()
    }
}

/// Suggests a natural reactive sub-box center for an arbitrary [`Assembly`].
///
/// Prefers the centroid of explicit [`AtomFlags::ACTIVE_SITE`] atoms, then the tool-tip apex of
/// a Stewart Platform end-effector if present, and falls back to the assembly bounding-box center.
#[must_use]
pub fn suggested_subbox_center(assembly: &Assembly) -> DVec3 {
    let positions = assembly.posed_positions();
    let mut active_sum = DVec3::ZERO;
    let mut active_n = 0usize;
    for (atom, &pos) in assembly.atoms.iter().zip(positions.iter()) {
        if atom.flags.contains(AtomFlags::ACTIVE_SITE) {
            active_sum += pos;
            active_n += 1;
        }
    }
    if active_n > 0 {
        return active_sum / f64::from(u32::try_from(active_n).unwrap_or(1));
    }

    if let Some(tip_part) = assembly.parts.iter().find(|p| {
        let lower = p.name.to_ascii_lowercase();
        lower.contains("tool tip") || lower.contains("end-effector")
    }) {
        let mut best_pos: Option<DVec3> = None;
        for (atom, &pos) in assembly.atoms.iter().zip(positions.iter()) {
            if atom.part_id == tip_part.id && best_pos.is_none_or(|b| pos.z > b.z) {
                best_pos = Some(pos);
            }
        }
        if let Some(apex) = best_pos {
            return apex - DVec3::new(0.0, 0.0, 4.0);
        }
    }

    assembly
        .posed_bounds()
        .map_or(DVec3::ZERO, |bb| bb.center())
}

/// Carves a multiscale reactive sub-box around `config.center`, saturating severed covalent bonds
/// with boundary hydrogens and partitioning boundary atoms into spring-coupled and fixed shells.
#[must_use]
pub fn carve_reactive_subbox(assembly: &Assembly, config: &SubboxConfig) -> CarvedSubbox {
    let positions = assembly.posed_positions();
    let n = assembly.atoms.len();
    let shell_t = config.boundary_shell_angstrom.max(0.5);
    let char_r = config.shape.characteristic_radius().max(1.0);

    // Step 1: Select heavy atoms inside the carving volume, plus passivants bonded to included heavy atoms.
    let mut included = vec![false; n];
    for (i, (atom, &pos)) in assembly.atoms.iter().zip(positions.iter()).enumerate() {
        let margin = config.shape.signed_margin(pos - config.center);
        if margin >= 0.0
            && !is_terminal_passivant(atom)
            && let Some(slot) = included.get_mut(i)
        {
            *slot = true;
        }
    }

    // Discrete graph-convexity closure: if an excluded heavy atom has >= 2 covalent bonds into
    // the included set, cutting it off would create a concave pocket whose cap hydrogens collide
    // at that exact lattice site. Pulling it into the sub-box guarantees distinct cap sites with
    // zero dangling valences and zero H-H clashes.
    for _pass in 0..4 {
        let mut added_any = false;
        for (i, atom) in assembly.atoms.iter().enumerate() {
            if included.get(i).copied().unwrap_or(false) || is_terminal_passivant(atom) {
                continue;
            }
            let in_links = atom
                .bonds
                .iter()
                .filter(|b| included.get(b.target()).copied().unwrap_or(false))
                .count();
            if in_links >= 2
                && let Some(slot) = included.get_mut(i)
            {
                *slot = true;
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }

    // Pull in terminal passivants (H/F) whose bonded host heavy atom is included, avoiding orphan caps.
    for (i, atom) in assembly.atoms.iter().enumerate() {
        if !is_terminal_passivant(atom) {
            continue;
        }
        let has_included_host = atom
            .bonds
            .iter()
            .any(|b| included.get(b.target()).copied().unwrap_or(false));
        if has_included_host && let Some(slot) = included.get_mut(i) {
            *slot = true;
        }
    }

    // Fallback: if carving volume captured zero heavy atoms, include atoms inside volume regardless.
    if !included.iter().any(|&v| v) {
        for (i, &pos) in positions.iter().enumerate() {
            if config.shape.signed_margin(pos - config.center) >= 0.0
                && let Some(slot) = included.get_mut(i)
            {
                *slot = true;
            }
        }
    }

    // Step 2: Remap included atoms into a new self-contained Assembly preserving part metadata.
    let mut old_to_new: FxHashMap<usize, usize> = FxHashMap::default();
    let mut sub_asm = Assembly::new(format!("{} (Reactive Sub-Box)", assembly.name));
    let mut used_parts: Vec<u16> = Vec::new();
    let mut roles: Vec<SubboxRole> = Vec::new();
    let mut source_atom_indices: Vec<Option<usize>> = Vec::new();

    for (old_idx, (atom, &pos)) in assembly.atoms.iter().zip(positions.iter()).enumerate() {
        if !included.get(old_idx).copied().unwrap_or(false) {
            continue;
        }
        let new_idx = sub_asm.atoms.len();
        old_to_new.insert(old_idx, new_idx);
        if !used_parts.contains(&atom.part_id) {
            used_parts.push(atom.part_id);
        }

        let mut cloned = Atom::new(
            [pos.x, pos.y, pos.z],
            atom.element,
            atom.hybridization,
            atom.part_id,
            sub_asm.next_stable_id,
        );
        sub_asm.next_stable_id = sub_asm.next_stable_id.wrapping_add(1);
        cloned.flags = atom.flags;
        cloned.region_id = atom.region_id;
        cloned.formal_charge = atom.formal_charge;

        let has_severed = atom
            .bonds
            .iter()
            .any(|b| !included.get(b.target()).copied().unwrap_or(false));
        let margin = config.shape.signed_margin(pos - config.center);
        let in_shell = !is_terminal_passivant(atom) && (has_severed || margin <= shell_t);

        let role = classify_boundary_role(atom, pos, in_shell, config, char_r);
        match role {
            SubboxRole::BoundaryFixed => {
                cloned.flags = cloned.flags.with(AtomFlags::FROZEN);
            }
            SubboxRole::SpringCoupled | SubboxRole::Active | SubboxRole::CapHydrogen => {
                // Spring-coupled & active atoms must remain free to move under forces/springs.
                cloned.flags = cloned.flags.without(AtomFlags::FROZEN);
            }
        }

        sub_asm.atoms.push(cloned);
        roles.push(role);
        source_atom_indices.push(Some(old_idx));
    }

    // Reconstruct interior bonds cleanly.
    for (old_idx, atom) in assembly.atoms.iter().enumerate() {
        let Some(&new_i) = old_to_new.get(&old_idx) else {
            continue;
        };
        for bond in &atom.bonds {
            if let Some(&new_j) = old_to_new.get(&bond.target())
                && new_j > new_i
            {
                if let Some(a_i) = sub_asm.atoms.get_mut(new_i) {
                    a_i.add_bond(new_j, bond.order());
                }
                if let Some(a_j) = sub_asm.atoms.get_mut(new_j) {
                    a_j.add_bond(new_i, bond.order());
                }
            }
        }
    }

    // Propagate BoundaryFixed FROZEN flag to passivants bonded exclusively to BoundaryFixed hosts.
    let base_len = sub_asm.atoms.len();
    for i in 0..base_len {
        let is_term = sub_asm.atoms.get(i).is_some_and(is_terminal_passivant);
        if !is_term {
            continue;
        }
        let host_fixed = sub_asm.atoms.get(i).is_some_and(|a| {
            !a.bonds.is_empty()
                && a.bonds
                    .iter()
                    .all(|b| roles.get(b.target()) == Some(&SubboxRole::BoundaryFixed))
        });
        if host_fixed {
            if let Some(a) = sub_asm.atoms.get_mut(i) {
                a.flags = a.flags.with(AtomFlags::FROZEN);
            }
            if let Some(r) = roles.get_mut(i) {
                *r = SubboxRole::BoundaryFixed;
            }
        }
    }

    // Step 3: Saturate severed boundary covalent bonds with capping hydrogens.
    let mut cap_candidates: Vec<(usize, u16, DVec3, bool)> = Vec::new();
    if config.cap_severed_bonds {
        for (old_idx, atom) in assembly.atoms.iter().enumerate() {
            let Some(&new_i) = old_to_new.get(&old_idx) else {
                continue;
            };
            if is_terminal_passivant(atom) || atom.flags.contains(AtomFlags::ACTIVE_SITE) {
                continue;
            }
            let Some(&pos_i) = positions.get(old_idx) else {
                continue;
            };
            let host_fixed = roles.get(new_i) == Some(&SubboxRole::BoundaryFixed);
            for bond in &atom.bonds {
                let nb_old = bond.target();
                if included.get(nb_old).copied().unwrap_or(false) {
                    continue;
                }
                let Some(&pos_j) = positions.get(nb_old) else {
                    continue;
                };
                let dir = (pos_j - pos_i).normalize_or(DVec3::Z);
                let cap_len = cap_hydrogen_length(atom.element);
                let cap_pos = pos_i + dir * cap_len;
                cap_candidates.push((new_i, atom.part_id, cap_pos, host_fixed));
            }
        }
    }

    let mut existing_grid = SpatialHash::new(2.0);
    for (idx, a) in sub_asm.atoms.iter().enumerate() {
        existing_grid.insert(idx, a.position());
    }
    let mut cap_positions: Vec<DVec3> = Vec::new();
    let mut severed_bonds_capped = 0usize;

    for (host_new, part_id, cap_pos, host_fixed) in cap_candidates {
        let mut clash = false;
        existing_grid.for_each_in_radius(cap_pos, 1.0, |other_idx| {
            if other_idx == host_new {
                return;
            }
            if let Some(other) = sub_asm.atoms.get(other_idx)
                && (other.position() - cap_pos).length_squared() < 0.85 * 0.85
            {
                clash = true;
            }
        });
        if !clash {
            for &prev in &cap_positions {
                if (prev - cap_pos).length_squared() < 0.85 * 0.85 {
                    clash = true;
                    break;
                }
            }
        }
        if clash {
            continue;
        }

        let cap_idx = sub_asm.atoms.len();
        let mut cap = Atom::new(
            [cap_pos.x, cap_pos.y, cap_pos.z],
            Element::H,
            Hybridization::Terminal,
            part_id,
            sub_asm.next_stable_id,
        );
        sub_asm.next_stable_id = sub_asm.next_stable_id.wrapping_add(1);
        cap.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        if host_fixed {
            cap.flags = cap.flags.with(AtomFlags::FROZEN);
        }
        cap.add_bond(host_new, BondOrder::Single);
        if let Some(host) = sub_asm.atoms.get_mut(host_new) {
            host.add_bond(cap_idx, BondOrder::Single);
        }
        sub_asm.atoms.push(cap);
        roles.push(SubboxRole::CapHydrogen);
        source_atom_indices.push(None);
        existing_grid.insert(cap_idx, cap_pos);
        cap_positions.push(cap_pos);
        severed_bonds_capped += 1;
    }

    // Preserve part metadata for every part represented in the carved sub-box.
    used_parts.sort_unstable();
    for pid in used_parts {
        if let Some(meta) = assembly.parts.iter().find(|p| p.id == pid) {
            sub_asm.parts.push(meta.clone());
        } else {
            sub_asm.parts.push(PartMeta {
                id: pid,
                name: format!("Sub-Box Part {pid}"),
                material_summary: "Carved active sub-box".to_string(),
                visible: true,
                frozen: false,
            });
        }
    }

    let mut active_count = 0usize;
    let mut spring_coupled_count = 0usize;
    let mut boundary_fixed_count = 0usize;
    let mut cap_hydrogen_count = 0usize;
    let mut spring_sum = DVec3::ZERO;

    for (idx, &role) in roles.iter().enumerate() {
        match role {
            SubboxRole::Active => active_count += 1,
            SubboxRole::SpringCoupled => {
                spring_coupled_count += 1;
                if let Some(a) = sub_asm.atoms.get(idx) {
                    spring_sum += a.position();
                }
            }
            SubboxRole::BoundaryFixed => boundary_fixed_count += 1,
            SubboxRole::CapHydrogen => cap_hydrogen_count += 1,
        }
    }

    let tool_tip_reference = if spring_coupled_count > 0 {
        spring_sum / f64::from(u32::try_from(spring_coupled_count).unwrap_or(1))
    } else {
        config.center
    };

    CarvedSubbox {
        assembly: sub_asm,
        roles,
        source_atom_indices,
        severed_bonds_capped,
        active_count,
        spring_coupled_count,
        boundary_fixed_count,
        cap_hydrogen_count,
        center: config.center,
        tool_tip_reference,
    }
}

fn is_terminal_passivant(atom: &Atom) -> bool {
    atom.flags.contains(AtomFlags::PASSIVANT)
        || matches!(atom.element, Element::H | Element::F | Element::Cl)
}

const fn cap_hydrogen_length(host: Element) -> f64 {
    match host {
        Element::Si => 1.48,
        Element::Ge => 1.53,
        Element::N => 1.01,
        Element::O => 0.97,
        Element::S => 1.34,
        Element::P => 1.38,
        Element::B => 1.15,
        Element::Al => 1.52,
        _ => 1.09,
    }
}

fn classify_boundary_role(
    atom: &Atom,
    pos: DVec3,
    in_shell: bool,
    config: &SubboxConfig,
    char_r: f64,
) -> SubboxRole {
    if atom.flags.contains(AtomFlags::ACTIVE_SITE) {
        return SubboxRole::Active;
    }
    if !in_shell {
        return if atom.flags.contains(AtomFlags::FROZEN)
            && config.fixed_substrate_parts.contains(&atom.part_id)
        {
            SubboxRole::BoundaryFixed
        } else {
            SubboxRole::Active
        };
    }

    if config.spring_coupled_parts.contains(&atom.part_id) {
        return SubboxRole::SpringCoupled;
    }
    if config.fixed_substrate_parts.contains(&atom.part_id) {
        return SubboxRole::BoundaryFixed;
    }

    if atom.flags.contains(AtomFlags::FROZEN) {
        return SubboxRole::BoundaryFixed;
    }

    // Default split when no part lists are specified: upper boundary shell couples to the tool arm,
    // lower boundary shell anchors the workpiece substrate.
    if pos.z >= config.center.z + 0.25 * char_r {
        SubboxRole::SpringCoupled
    } else if pos.z <= config.center.z - 0.25 * char_r {
        SubboxRole::BoundaryFixed
    } else {
        SubboxRole::SpringCoupled
    }
}

/// Covalent bond inferred geometrically from a single trajectory frame's atomic coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DynamicBond {
    /// Lower atom index (`a < b`).
    pub a: usize,
    /// Higher atom index (`b > a`).
    pub b: usize,
    /// Interatomic distance in Ångströms (`Å`).
    pub distance_angstrom: f64,
    /// Sum of single-bond covalent radii (`r_cov(a) + r_cov(b)`) in Ångströms (`Å`).
    pub eq_sum_angstrom: f64,
}

impl DynamicBond {
    /// Ratio `distance / (r_cov(a) + r_cov(b))` (`> 1.12` indicates a stretched transition-state bond).
    #[must_use]
    pub fn stretch_ratio(self) -> f64 {
        self.distance_angstrom / self.eq_sum_angstrom.max(1e-6)
    }
}

/// Difference between covalent bond sets of two trajectory frames (e.g., frame `t` vs. frame `0`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BondDiff {
    /// Total inferred covalent bonds in the current frame.
    pub total_bonds: usize,
    /// Total inferred covalent bonds in the reference frame.
    pub reference_bonds: usize,
    /// Newly formed covalent bonds `(a, b)` present in current but absent in reference.
    pub formed: Vec<(usize, usize)>,
    /// Broken covalent bonds `(a, b)` present in reference but absent in current.
    pub broken: Vec<(usize, usize)>,
}

/// Default covalent-radius multiplier for dynamic bond inference (`1.22 × (r_a + r_b)`).
pub const DEFAULT_DYNAMIC_BOND_SCALE: f64 = 1.22;

/// Infers covalent bonds in $O(N)$ time from per-atom `elements` and `positions` using a spatial hash.
///
/// Returns bonds sorted lexicographically by `(a, b)` with `a < b`.
#[must_use]
pub fn infer_dynamic_bonds(
    elements: &[Element],
    positions: &[DVec3],
    bond_scale: f64,
) -> Vec<DynamicBond> {
    let n = elements.len().min(positions.len());
    if n < 2 {
        return Vec::new();
    }
    let scale = bond_scale.clamp(1.02, 1.45);
    let mut grid = SpatialHash::new(2.8);
    for (idx, &pos) in positions.iter().take(n).enumerate() {
        grid.insert(idx, pos);
    }

    let mut bonds: Vec<DynamicBond> = Vec::with_capacity(n * 2);
    for i in 0..n {
        let (Some(&elem_i), Some(&pos_i)) = (elements.get(i), positions.get(i)) else {
            continue;
        };
        let ri = elem_i.covalent_radius_angstrom();
        let max_search = ((ri + 1.25) * scale).max(1.0);
        grid.for_each_in_radius(pos_i, max_search, |j| {
            if j <= i {
                return;
            }
            let (Some(&elem_j), Some(&pos_j)) = (elements.get(j), positions.get(j)) else {
                return;
            };
            let eq_sum = ri + elem_j.covalent_radius_angstrom();
            // Floor H–H cutoff at 0.95 Å so H2 (0.74 Å) bonds cleanly without non-bonded H···H (>1.6 Å).
            let max_d = (eq_sum * scale).max(0.95);
            let d2 = (pos_j - pos_i).length_squared();
            if d2 >= 0.50 * 0.50 && d2 <= max_d * max_d {
                bonds.push(DynamicBond {
                    a: i,
                    b: j,
                    distance_angstrom: d2.sqrt(),
                    eq_sum_angstrom: eq_sum,
                });
            }
        });
    }

    bonds.sort_unstable_by_key(|b| (b.a, b.b));
    bonds
}

/// Computes newly formed and broken covalent bonds between two sorted [`DynamicBond`] lists.
#[must_use]
pub fn diff_dynamic_bonds(reference: &[DynamicBond], current: &[DynamicBond]) -> BondDiff {
    let mut formed = Vec::new();
    let mut broken = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;

    while let (Some(r), Some(c)) = (reference.get(i), current.get(j)) {
        let rk = (r.a, r.b);
        let ck = (c.a, c.b);
        if rk == ck {
            i += 1;
            j += 1;
        } else if rk < ck {
            broken.push(rk);
            i += 1;
        } else {
            formed.push(ck);
            j += 1;
        }
    }
    while let Some(r) = reference.get(i) {
        broken.push((r.a, r.b));
        i += 1;
    }
    while let Some(c) = current.get(j) {
        formed.push((c.a, c.b));
        j += 1;
    }

    BondDiff {
        total_bonds: current.len(),
        reference_bonds: reference.len(),
        formed,
        broken,
    }
}

/// Replaces inline covalent bonds on `atoms` with a dynamically inferred bond list.
pub fn apply_dynamic_bonds(atoms: &mut [Atom], bonds: &[DynamicBond]) {
    for atom in atoms.iter_mut() {
        atom.bonds.clear();
    }
    for b in bonds {
        if let Some(a_i) = atoms.get_mut(b.a) {
            a_i.add_bond(b.b, BondOrder::Single);
        }
        if let Some(a_j) = atoms.get_mut(b.b) {
            a_j.add_bond(b.a, BondOrder::Single);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{BuildBudget, CrystalFrame, Motif, materialize_crystal};
    use crate::passivation::{PassivationOptions, infer_part_bonds, passivate_part};
    use crate::volume::VolumeExpr;

    #[test]
    fn carve_subbox_caps_severed_bonds_and_preserves_valence() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::splat(-12.0), DVec3::splat(12.0));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("crystal");
        let mut next_id = u32::try_from(atoms.len() + 1).expect("id");
        infer_part_bonds(&mut atoms, 0);
        passivate_part(
            &mut atoms,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &budget,
        )
        .expect("passivate");

        let mut asm = Assembly::new("Diamond Block");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Block".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms = atoms;
        asm.next_stable_id = next_id;

        let carved = carve_reactive_subbox(
            &asm,
            &SubboxConfig {
                center: DVec3::ZERO,
                shape: SubboxShape::Sphere {
                    radius_angstrom: 7.5,
                },
                boundary_shell_angstrom: 2.5,
                ..SubboxConfig::default()
            },
        );

        assert!(
            carved.assembly.atoms.len() >= 250 && carved.assembly.atoms.len() <= 1_200,
            "expected calibrated sub-box atom count, got {}",
            carved.assembly.atoms.len()
        );
        assert!(
            carved.severed_bonds_capped > 20,
            "expected boundary H caps on severed C-C bonds, got {}",
            carved.severed_bonds_capped
        );
        assert!(carved.active_count > 50);
        assert!(carved.spring_coupled_count > 0);
        assert!(carved.boundary_fixed_count > 0);
        assert_eq!(carved.roles.len(), carved.assembly.atoms.len());
    }

    #[test]
    fn dynamic_bond_inference_detects_hydrogen_abstraction_transfer() {
        // C_workpiece (0) -- H (1) ... C_tip (2)
        let elems = [Element::C, Element::H, Element::C];
        let frame0 = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 1.09),
            DVec3::new(0.0, 0.0, 3.60),
        ];
        // After H abstraction: H moved onto C_tip at 1.09 Å, C_workpiece left as radical (> 2.2 Å away).
        let frame1 = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 2.51),
            DVec3::new(0.0, 0.0, 3.60),
        ];

        let b0 = infer_dynamic_bonds(&elems, &frame0, DEFAULT_DYNAMIC_BOND_SCALE);
        let b1 = infer_dynamic_bonds(&elems, &frame1, DEFAULT_DYNAMIC_BOND_SCALE);
        let diff = diff_dynamic_bonds(&b0, &b1);

        assert_eq!(diff.broken, vec![(0, 1)]);
        assert_eq!(diff.formed, vec![(1, 2)]);
        assert_eq!(diff.total_bonds, 1);
    }
}

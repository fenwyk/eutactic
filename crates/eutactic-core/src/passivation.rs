//! Covalent bond inference, diamond `(100) 2×1` dimer reconstruction, virtual-carbon
//! concave-corner clash detection, and region-scoped surface passivation.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::element::{Atom, AtomFlags, BondOrder, Element, Hybridization};
use crate::lattice::BuildBudget;
use crate::spatial::SpatialHash;
use crate::volume::{MaterializeError, VolumeExpr};

/// Species placed on dangling surface bonds during passivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Passivant {
    /// Terminate with hydrogen (`C–H = 1.09 Å`).
    Hydrogen,
    /// Terminate with fluorine (`C–F = 1.35 Å`).
    Fluorine,
    /// Terminate with chlorine (`C–Cl = 1.77 Å`, `Si–Cl = 2.04 Å`).
    Chlorine,
    /// Leave bare as an intentional mechanosynthesis active site.
    BareActiveSite,
}

impl Passivant {
    /// Plain-language name for UI controls.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Hydrogen => "Hydrogen (H)",
            Self::Fluorine => "Fluorine (F)",
            Self::Chlorine => "Chlorine (Cl)",
            Self::BareActiveSite => "Bare active site",
        }
    }

    #[must_use]
    const fn element_and_bond_length(self, host: Element) -> Option<(Element, f64)> {
        match self {
            Self::Hydrogen => {
                let d = match host {
                    Element::C => 1.09,
                    Element::Si => 1.48,
                    Element::Ge => 1.53,
                    _ => host.covalent_radius_angstrom() + Element::H.covalent_radius_angstrom(),
                };
                Some((Element::H, d))
            }
            Self::Fluorine => {
                let d = match host {
                    Element::C => 1.35,
                    Element::Si => 1.58,
                    _ => host.covalent_radius_angstrom() + Element::F.covalent_radius_angstrom(),
                };
                Some((Element::F, d))
            }
            Self::Chlorine => {
                let d = match host {
                    Element::C => 1.77,
                    Element::Si => 2.04,
                    _ => host.covalent_radius_angstrom() + Element::Cl.covalent_radius_angstrom(),
                };
                Some((Element::Cl, d))
            }
            Self::BareActiveSite => None,
        }
    }
}

/// Resolution policy when virtual-carbon projections collide in a concave edge or corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConcavePolicy {
    /// Bridge the colliding site with a real covalent atom (`C`, `O`, or `N`).
    FillWith(Element),
    /// Skip placing colliding passivants and let Atomic DRC flag the site explicitly.
    FlagOnly,
}

/// Region-scoped surface passivation rule evaluated in order (first matching region wins).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassivationRegion {
    /// Volume where this rule applies, or `None` for the entire part.
    pub region: Option<VolumeExpr>,
    /// Passivation species to apply inside `region`.
    pub passivant: Passivant,
}

/// Full configuration for surface chemistry on a single part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassivationOptions {
    /// Enable `(100) 2×1` diamond dimer-row reconstruction before passivation.
    pub reconstruct_100_dimers: bool,
    /// Preferred dimer-row pairing axis in world coordinates (default `[1, 1, 0]` normalized).
    pub dimer_axis: DVec3,
    /// How to resolve concave corner/edge H-overcrowding detected via virtual-carbon overlap.
    pub concave_policy: ConcavePolicy,
    /// Ordered region overrides evaluated before `default_passivant`.
    pub regions: Vec<PassivationRegion>,
    /// Default passivation species outside custom regions.
    pub default_passivant: Passivant,
}

impl Default for PassivationOptions {
    fn default() -> Self {
        Self {
            reconstruct_100_dimers: false,
            dimer_axis: DVec3::new(1.0, 1.0, 0.0).normalize(),
            concave_policy: ConcavePolicy::FillWith(Element::C),
            regions: Vec::new(),
            default_passivant: Passivant::Hydrogen,
        }
    }
}

/// Telemetry returned by [`passivate_part`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassivationStats {
    /// Number of `(100) 2×1` dimer bonds formed.
    pub dimers_formed: usize,
    /// Number of concave-clash clusters detected via virtual-carbon projection.
    pub concave_clashes_detected: usize,
    /// Number of concave bridging atoms inserted.
    pub concave_bridges_inserted: usize,
    /// Number of passivant atoms (`H`/`F`) added.
    pub passivants_added: usize,
}

/// Infers covalent bonds among atoms belonging to `part_id` using covalent radii.
pub fn infer_part_bonds(atoms: &mut [Atom], part_id: u16) {
    let mut part_indices: Vec<usize> = Vec::with_capacity(atoms.len());
    let mut grid = SpatialHash::with_capacity(2.6, atoms.len() / 4 + 1);

    for (idx, atom) in atoms.iter().enumerate() {
        if atom.part_id == part_id {
            part_indices.push(idx);
            grid.insert(idx, atom.position());
        }
    }

    // Collect candidate pairs sorted by distance so shortest physical bonds always win.
    let mut pairs: Vec<(f64, usize, usize, BondOrder)> = Vec::new();
    for &i in &part_indices {
        let Some(ai) = atoms.get(i) else {
            continue;
        };
        let pi = ai.position();
        let ri = ai.element.covalent_radius_angstrom();
        let hyb_i = ai.hybridization;
        // Max covalent radius in Element::ALL is Al (1.21 Å); 1.25 Å margin ensures Ge–Ge / Al–Al bonds are never clipped.
        let max_search = 1.22 * (ri + 1.25);

        grid.for_each_in_radius(pi, max_search, |j| {
            if j <= i {
                return;
            }
            let Some(aj) = atoms.get(j) else {
                return;
            };
            let max_bond = 1.22 * (ri + aj.element.covalent_radius_angstrom());
            let d2 = pi.distance_squared(aj.position());
            if d2 > 0.16 && d2 <= max_bond * max_bond {
                let order = if hyb_i == Hybridization::Sp2 && aj.hybridization == Hybridization::Sp2
                {
                    BondOrder::Aromatic
                } else {
                    BondOrder::Single
                };
                pairs.push((d2, i, j, order));
            }
        });
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    for (_, i, j, order) in pairs {
        let can_bond = match (atoms.get(i), atoms.get(j)) {
            (Some(ai), Some(aj)) => {
                ai.bond_count() < ai.target_valence() && aj.bond_count() < aj.target_valence()
            }
            _ => false,
        };
        if can_bond {
            if let Some(ai) = atoms.get_mut(i) {
                ai.add_bond(j, order);
            }
            if let Some(aj) = atoms.get_mut(j) {
                aj.add_bond(i, order);
            }
        }
    }
}

/// Forms diamond `(100) 2×1` surface dimers among 2-coordinated `sp3` surface carbons.
pub fn reconstruct_diamond_100_dimers(
    atoms: &mut [Atom],
    part_id: u16,
    dimer_axis: DVec3,
) -> usize {
    let axis = dimer_axis.normalize_or(DVec3::new(1.0, 1.0, 0.0).normalize());
    let mut grid = SpatialHash::new(3.0);
    let mut candidates: Vec<usize> = Vec::new();

    for (idx, atom) in atoms.iter().enumerate() {
        if atom.part_id == part_id
            && atom.element == Element::C
            && atom.hybridization == Hybridization::Sp3
            && atom.bond_count() == 2
        {
            candidates.push(idx);
            grid.insert(idx, atom.position());
        }
    }

    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for &i in &candidates {
        let Some(ai) = atoms.get(i) else {
            continue;
        };
        if ai.bonds.len() != 2 {
            continue;
        }
        let pi = ai.position();
        let (Some(bi0), Some(bi1)) = (ai.bonds.first(), ai.bonds.get(1)) else {
            continue;
        };
        let (Some(pi0), Some(pi1)) = (
            atoms.get(bi0.target()).map(Atom::position),
            atoms.get(bi1.target()).map(Atom::position),
        ) else {
            continue;
        };
        let sub_axis_i = (pi1 - pi0).normalize_or(DVec3::ZERO);
        let outward_i = (pi - (pi0 + pi1) * 0.5).normalize_or(DVec3::Z);

        grid.for_each_in_radius(pi, 2.85, |j| {
            if j <= i {
                return;
            }
            let Some(aj) = atoms.get(j) else {
                return;
            };
            if aj.bonds.len() != 2 || ai.is_bonded_to(j) {
                return;
            }
            // True (100) 2×1 dimers bridge across the open trough into 5-membered rings;
            // two carbons sharing a subsurface neighbor can NEVER dimerize (3-membered cyclopropane).
            let shares_neighbor = ai.bonds.iter().any(|b| aj.is_bonded_to(b.target()));
            if shares_neighbor {
                return;
            }
            let (Some(bj0), Some(bj1)) = (aj.bonds.first(), aj.bonds.get(1)) else {
                return;
            };
            let (Some(pj0), Some(pj1)) = (
                atoms.get(bj0.target()).map(Atom::position),
                atoms.get(bj1.target()).map(Atom::position),
            ) else {
                return;
            };
            let pj = aj.position();
            let sub_axis_j = (pj1 - pj0).normalize_or(DVec3::ZERO);
            let outward_j = (pj - (pj0 + pj1) * 0.5).normalize_or(DVec3::Z);
            if outward_i.dot(outward_j) < 0.85 {
                return;
            }
            let delta = pj - pi;
            let dist = delta.length();
            // Ideal diamond (100) nearest surface C–C spacing is a / sqrt(2) ≈ 2.522 Å.
            if (2.25..=2.75).contains(&dist) {
                let dir = delta / dist;
                // Dangling bonds lie perpendicular to each atom's subsurface-neighbor bridge axis.
                if dir.dot(sub_axis_i).abs() > 0.25 || dir.dot(sub_axis_j).abs() > 0.25 {
                    return;
                }
                let align = dir.dot(axis).abs();
                let ortho_in_plane = dir.cross(outward_i).dot(axis).abs();
                if align > 0.85 || ortho_in_plane > 0.85 {
                    pairs.push((dist, i, j));
                }
            }
        });
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut paired = vec![false; atoms.len()];
    let mut formed = 0usize;

    for (_, i, j) in pairs {
        if paired.get(i).copied().unwrap_or(true) || paired.get(j).copied().unwrap_or(true) {
            continue;
        }
        let (Some(pi), Some(pj)) = (
            atoms.get(i).map(Atom::position),
            atoms.get(j).map(Atom::position),
        ) else {
            continue;
        };
        let delta = pj - pi;
        let dist = delta.length();
        if dist < 1e-6 {
            continue;
        }
        // Pull each dimer atom symmetrically inward to the 1.62 Å reconstructed C–C dimer length.
        let shift = (delta / dist) * ((dist - 1.62).max(0.0) * 0.50);
        if let Some(ai) = atoms.get_mut(i) {
            let new_p = pi + shift;
            ai.pos = [new_p.x, new_p.y, new_p.z];
            ai.add_bond(j, BondOrder::Reconstructed);
            ai.flags = ai
                .flags
                .with(AtomFlags::RECONSTRUCTED)
                .with(AtomFlags::SURFACE);
        }
        if let Some(aj) = atoms.get_mut(j) {
            let new_p = pj - shift;
            aj.pos = [new_p.x, new_p.y, new_p.z];
            aj.add_bond(i, BondOrder::Reconstructed);
            aj.flags = aj
                .flags
                .with(AtomFlags::RECONSTRUCTED)
                .with(AtomFlags::SURFACE);
        }
        if let Some(slot) = paired.get_mut(i) {
            *slot = true;
        }
        if let Some(slot) = paired.get_mut(j) {
            *slot = true;
        }
        formed += 1;
    }

    formed
}

/// Runs surface reconstruction, virtual-carbon concave clash resolution, and region-scoped
/// passivation on `part_id` without altering any base atom's index or `stable_id`.
pub fn passivate_part(
    atoms: &mut Vec<Atom>,
    part_id: u16,
    opts: &PassivationOptions,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<PassivationStats, MaterializeError> {
    let mut stats = PassivationStats::default();

    if opts.reconstruct_100_dimers {
        stats.dimers_formed = reconstruct_diamond_100_dimers(atoms, part_id, opts.dimer_axis);
    }

    // Step 1: Collect missing bond vectors for every under-coordinated atom in this part.
    struct VirtualSite {
        host_idx: usize,
        dir: DVec3,
        v_pos: DVec3,
        resolved: bool,
    }

    let mut virtual_sites: Vec<VirtualSite> = Vec::new();
    let base_len = atoms.len();

    for idx in 0..base_len {
        if idx & 4095 == 0 {
            budget.check_cancelled()?;
        }
        let Some(atom) = atoms.get(idx) else {
            continue;
        };
        if atom.part_id != part_id
            || atom.flags.contains(AtomFlags::PASSIVANT)
            || atom.flags.contains(AtomFlags::ACTIVE_SITE)
        {
            continue;
        }
        let missing = atom.target_valence().saturating_sub(atom.bond_count());
        if missing == 0 {
            continue;
        }
        let neighbor_dirs: Vec<DVec3> = atom
            .bonds
            .iter()
            .filter_map(|b| atoms.get(b.target()))
            .map(|n| (n.position() - atom.position()).normalize_or(DVec3::Z))
            .collect();

        let missing_dirs = compute_missing_bond_dirs(atom.hybridization, &neighbor_dirs, missing);
        let v_len = 2.0 * atom.element.covalent_radius_angstrom();
        let host_pos = atom.position();

        for dir in missing_dirs {
            virtual_sites.push(VirtualSite {
                host_idx: idx,
                dir,
                v_pos: host_pos + dir * v_len,
                resolved: false,
            });
        }
    }

    // Mark surface atoms.
    for vs in &virtual_sites {
        if let Some(host) = atoms.get_mut(vs.host_idx) {
            host.flags = host.flags.with(AtomFlags::SURFACE);
        }
    }

    // Step 2: Detect concave clashes via coinciding virtual-carbon extensions.
    let mut v_grid = SpatialHash::with_capacity(1.0, virtual_sites.len() / 2 + 1);
    for (vi, vs) in virtual_sites.iter().enumerate() {
        v_grid.insert(vi, vs.v_pos);
    }

    let mut visited = vec![false; virtual_sites.len()];
    let mut concave_clusters: Vec<Vec<usize>> = Vec::new();

    for vi in 0..virtual_sites.len() {
        if vi & 4095 == 0 {
            budget.check_cancelled()?;
        }
        if visited.get(vi).copied().unwrap_or(true) {
            continue;
        }
        let Some(seed) = virtual_sites.get(vi) else {
            continue;
        };
        let mut cluster = vec![vi];
        v_grid.for_each_in_radius(seed.v_pos, 0.55, |vj| {
            if vj != vi
                && !visited.get(vj).copied().unwrap_or(true)
                && let Some(other) = virtual_sites.get(vj)
                && other.host_idx != seed.host_idx
                && other.v_pos.distance_squared(seed.v_pos) < 0.55 * 0.55
            {
                cluster.push(vj);
            }
        });
        if cluster.len() >= 2 {
            // Avoid bridging flat (100) dihydride pairs (whose hosts are ~2.52 Å apart with
            // nearly parallel missing bonds); genuine concave pockets converge inward.
            let mut is_converging = false;
            if let (Some(&a_i), Some(&b_i)) = (cluster.first(), cluster.get(1))
                && let (Some(va), Some(vb)) = (virtual_sites.get(a_i), virtual_sites.get(b_i))
            {
                is_converging = va.dir.dot(vb.dir) < 0.5;
            }
            if is_converging {
                for &member in &cluster {
                    if let Some(slot) = visited.get_mut(member) {
                        *slot = true;
                    }
                }
                concave_clusters.push(cluster);
            }
        }
    }

    stats.concave_clashes_detected = concave_clusters.len();

    let mut inserted_bridges: Vec<usize> = Vec::new();
    if let ConcavePolicy::FillWith(bridge_elem) = opts.concave_policy
        && !concave_clusters.is_empty()
    {
        // Compute candidate bridge positions and a tight padded AABB so proximity checks
        // query an O(1) spatial hash instead of scanning all part atoms per cluster.
        let mut candidates: Vec<(Vec<usize>, DVec3)> = Vec::with_capacity(concave_clusters.len());
        let mut bb_min = DVec3::splat(f64::INFINITY);
        let mut bb_max = DVec3::splat(f64::NEG_INFINITY);
        for cluster in concave_clusters {
            let mut sum = DVec3::ZERO;
            let mut count = 0.0;
            for &vi in &cluster {
                if let Some(vs) = virtual_sites.get(vi) {
                    sum += vs.v_pos;
                    count += 1.0;
                }
            }
            if count < 2.0 {
                continue;
            }
            let bridge_pos = sum / count;
            bb_min = bb_min.min(bridge_pos);
            bb_max = bb_max.max(bridge_pos);
            candidates.push((cluster, bridge_pos));
        }
        let pad = DVec3::splat(1.25);
        let box_min = bb_min - pad;
        let box_max = bb_max + pad;
        let mut existing_grid = SpatialHash::with_capacity(1.2, candidates.len().max(16));
        if !candidates.is_empty() {
            for (idx, a) in atoms.iter().enumerate() {
                if a.part_id != part_id {
                    continue;
                }
                let p = a.position();
                if p.x >= box_min.x
                    && p.x <= box_max.x
                    && p.y >= box_min.y
                    && p.y <= box_max.y
                    && p.z >= box_min.z
                    && p.z <= box_max.z
                {
                    existing_grid.insert(idx, p);
                }
            }
        }
        for (cluster, bridge_pos) in candidates {
            budget.check_cancelled()?;
            // Skip if another atom already occupies this site (< 1.1 Å).
            let mut too_close = false;
            existing_grid.for_each_in_radius(bridge_pos, 1.1, |idx| {
                if !too_close
                    && let Some(a) = atoms.get(idx)
                    && a.position().distance_squared(bridge_pos) < 1.1 * 1.1
                {
                    too_close = true;
                }
            });
            if too_close {
                continue;
            }
            budget.check_count(atoms.len() + 1)?;
            let bridge_idx = atoms.len();
            let hyb = match bridge_elem {
                Element::C | Element::Si | Element::Ge => Hybridization::Sp3,
                _ => Hybridization::Unassigned,
            };
            let mut bridge_atom = Atom::new(
                [bridge_pos.x, bridge_pos.y, bridge_pos.z],
                bridge_elem,
                hyb,
                part_id,
                *next_stable_id,
            );
            *next_stable_id = next_stable_id.wrapping_add(1);
            bridge_atom.flags = AtomFlags::CONCAVE_BRIDGE.with(AtomFlags::SURFACE);

            let mut hosts = Vec::new();
            for &vi in &cluster {
                if let Some(vs) = virtual_sites.get_mut(vi) {
                    vs.resolved = true;
                    hosts.push(vs.host_idx);
                }
            }
            for &host_idx in &hosts {
                bridge_atom.add_bond(host_idx, BondOrder::Single);
            }
            atoms.push(bridge_atom);
            existing_grid.insert(bridge_idx, bridge_pos);
            for host_idx in hosts {
                if let Some(host) = atoms.get_mut(host_idx) {
                    host.add_bond(bridge_idx, BondOrder::Single);
                }
            }
            inserted_bridges.push(bridge_idx);
            stats.concave_bridges_inserted += 1;
        }
    } else {
        for cluster in concave_clusters {
            // Leave unresolved so Atomic DRC reports the dangling/clashing concave pocket.
            for &vi in &cluster {
                if let Some(vs) = virtual_sites.get_mut(vi) {
                    vs.resolved = true;
                }
            }
        }
    }

    // Stitch adjacent concave-bridge atoms along a crease into continuous covalent bonds
    // before projecting their remaining open valences to passivants.
    if inserted_bridges.len() >= 2 {
        let mut bridge_grid = SpatialHash::new(2.2);
        for &bi in &inserted_bridges {
            if let Some(ba) = atoms.get(bi) {
                bridge_grid.insert(bi, ba.position());
            }
        }
        let mut stitch_pairs: Vec<(f64, usize, usize)> = Vec::new();
        for &bi in &inserted_bridges {
            let Some(ba) = atoms.get(bi) else {
                continue;
            };
            let pi = ba.position();
            let ri = ba.element.covalent_radius_angstrom();
            bridge_grid.for_each_in_radius(pi, 2.2, |bj| {
                if bj <= bi {
                    return;
                }
                let Some(bb) = atoms.get(bj) else {
                    return;
                };
                if ba.is_bonded_to(bj) {
                    return;
                }
                let max_b = 1.24 * (ri + bb.element.covalent_radius_angstrom());
                let d2 = pi.distance_squared(bb.position());
                if d2 > 0.64 && d2 <= max_b * max_b {
                    stitch_pairs.push((d2, bi, bj));
                }
            });
        }
        stitch_pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (_, bi, bj) in stitch_pairs {
            let can = match (atoms.get(bi), atoms.get(bj)) {
                (Some(a), Some(b)) => {
                    a.bond_count() < a.target_valence() && b.bond_count() < b.target_valence()
                }
                _ => false,
            };
            if can {
                if let Some(a) = atoms.get_mut(bi) {
                    a.add_bond(bj, BondOrder::Single);
                }
                if let Some(b) = atoms.get_mut(bj) {
                    b.add_bond(bi, BondOrder::Single);
                }
            }
        }
    }

    // Passivate remaining open valences on all inserted concave bridge atoms.
    for bridge_idx in inserted_bridges {
        if let Some(ba) = atoms.get(bridge_idx) {
            let rem = ba.target_valence().saturating_sub(ba.bond_count());
            if rem > 0 {
                let bridge_pos = ba.position();
                let ndirs: Vec<DVec3> = ba
                    .bonds
                    .iter()
                    .filter_map(|b| atoms.get(b.target()))
                    .map(|n| (n.position() - bridge_pos).normalize_or(DVec3::Z))
                    .collect();
                let extra_dirs = compute_missing_bond_dirs(ba.hybridization, &ndirs, rem);
                for dir in extra_dirs {
                    virtual_sites.push(VirtualSite {
                        host_idx: bridge_idx,
                        dir,
                        v_pos: bridge_pos + dir * 1.544,
                        resolved: false,
                    });
                }
            }
        }
    }

    // Step 2b: Close any enclosed >=3-host single-atom vacancy pinholes formed between original
    // surface atoms and newly inserted concave bridges (e.g. inside curved spherical sockets),
    // without touching 2-host surfaces or shrinking cavity walls.
    if let ConcavePolicy::FillWith(bridge_elem) = opts.concave_policy {
        let mut p_grid = SpatialHash::with_capacity(1.0, virtual_sites.len() / 2 + 1);
        for (vi, vs) in virtual_sites.iter().enumerate() {
            if !vs.resolved {
                p_grid.insert(vi, vs.v_pos);
            }
        }
        let mut p_visited = vec![false; virtual_sites.len()];
        let mut pinhole_clusters: Vec<Vec<usize>> = Vec::new();
        for vi in 0..virtual_sites.len() {
            if vi & 4095 == 0 {
                budget.check_cancelled()?;
            }
            let Some(seed) = virtual_sites.get(vi) else {
                continue;
            };
            if seed.resolved || p_visited.get(vi).copied().unwrap_or(true) {
                continue;
            }
            let mut cluster = vec![vi];
            p_grid.for_each_in_radius(seed.v_pos, 0.55, |vj| {
                if vj != vi
                    && !p_visited.get(vj).copied().unwrap_or(true)
                    && let Some(other) = virtual_sites.get(vj)
                    && !other.resolved
                    && other.host_idx != seed.host_idx
                    && other.v_pos.distance_squared(seed.v_pos) < 0.55 * 0.55
                {
                    cluster.push(vj);
                }
            });
            if cluster.len() >= 3 {
                for &member in &cluster {
                    if let Some(slot) = p_visited.get_mut(member) {
                        *slot = true;
                    }
                }
                pinhole_clusters.push(cluster);
            }
        }
        let mut pinhole_candidates: Vec<(Vec<usize>, DVec3)> =
            Vec::with_capacity(pinhole_clusters.len());
        let mut p_bb_min = DVec3::splat(f64::INFINITY);
        let mut p_bb_max = DVec3::splat(f64::NEG_INFINITY);
        for cluster in pinhole_clusters {
            let mut sum = DVec3::ZERO;
            let mut count = 0.0;
            for &vi in &cluster {
                if let Some(vs) = virtual_sites.get(vi) {
                    sum += vs.v_pos;
                    count += 1.0;
                }
            }
            if count < 3.0 {
                continue;
            }
            let bridge_pos = sum / count;
            p_bb_min = p_bb_min.min(bridge_pos);
            p_bb_max = p_bb_max.max(bridge_pos);
            pinhole_candidates.push((cluster, bridge_pos));
        }
        let mut pinhole_atom_grid =
            SpatialHash::with_capacity(1.2, pinhole_candidates.len().max(16));
        if !pinhole_candidates.is_empty() {
            let pad = DVec3::splat(1.25);
            let box_min = p_bb_min - pad;
            let box_max = p_bb_max + pad;
            for (idx, a) in atoms.iter().enumerate() {
                if a.part_id != part_id {
                    continue;
                }
                let p = a.position();
                if p.x >= box_min.x
                    && p.x <= box_max.x
                    && p.y >= box_min.y
                    && p.y <= box_max.y
                    && p.z >= box_min.z
                    && p.z <= box_max.z
                {
                    pinhole_atom_grid.insert(idx, p);
                }
            }
        }
        for (cluster, bridge_pos) in pinhole_candidates {
            budget.check_cancelled()?;
            let mut too_close = false;
            pinhole_atom_grid.for_each_in_radius(bridge_pos, 1.1, |idx| {
                if !too_close
                    && let Some(a) = atoms.get(idx)
                    && a.position().distance_squared(bridge_pos) < 1.1 * 1.1
                {
                    too_close = true;
                }
            });
            if too_close {
                continue;
            }
            budget.check_count(atoms.len() + 1)?;
            let bridge_idx = atoms.len();
            let hyb = match bridge_elem {
                Element::C | Element::Si | Element::Ge => Hybridization::Sp3,
                _ => Hybridization::Unassigned,
            };
            let mut bridge_atom = Atom::new(
                [bridge_pos.x, bridge_pos.y, bridge_pos.z],
                bridge_elem,
                hyb,
                part_id,
                *next_stable_id,
            );
            *next_stable_id = next_stable_id.wrapping_add(1);
            bridge_atom.flags = AtomFlags::CONCAVE_BRIDGE.with(AtomFlags::SURFACE);

            let max_val = bridge_atom.target_valence();
            let mut hosts: Vec<usize> = Vec::new();
            for &vi in &cluster {
                if let Some(vs) = virtual_sites.get_mut(vi) {
                    let h_idx = vs.host_idx;
                    let can_host = atoms
                        .get(h_idx)
                        .is_some_and(|h| h.bond_count() < h.target_valence());
                    if can_host && !hosts.contains(&h_idx) && hosts.len() < max_val {
                        vs.resolved = true;
                        hosts.push(h_idx);
                    }
                }
            }
            if hosts.len() < 3 {
                continue;
            }
            for &host_idx in &hosts {
                bridge_atom.add_bond(host_idx, BondOrder::Single);
            }
            atoms.push(bridge_atom);
            pinhole_atom_grid.insert(bridge_idx, bridge_pos);
            for host_idx in &hosts {
                if let Some(host) = atoms.get_mut(*host_idx) {
                    host.add_bond(bridge_idx, BondOrder::Single);
                }
            }
            stats.concave_bridges_inserted += 1;

            if let Some(ba) = atoms.get(bridge_idx) {
                let rem = ba.target_valence().saturating_sub(ba.bond_count());
                if rem > 0 {
                    let ndirs: Vec<DVec3> = ba
                        .bonds
                        .iter()
                        .filter_map(|b| atoms.get(b.target()))
                        .map(|n| (n.position() - bridge_pos).normalize_or(DVec3::Z))
                        .collect();
                    for dir in compute_missing_bond_dirs(ba.hybridization, &ndirs, rem) {
                        virtual_sites.push(VirtualSite {
                            host_idx: bridge_idx,
                            dir,
                            v_pos: bridge_pos + dir * 1.544,
                            resolved: false,
                        });
                    }
                }
            }
        }
    }

    // Step 3: Place region-scoped passivants on all remaining open valences.
    let mut placed_passivants: Vec<(usize, usize, f64)> = Vec::new();

    for vs in virtual_sites {
        if vs.resolved {
            continue;
        }
        budget.check_cancelled()?;
        let Some((host_pos, host_elem)) = atoms.get(vs.host_idx).map(|a| (a.position(), a.element))
        else {
            continue;
        };

        let species = resolve_passivant(host_pos, opts);
        let Some((p_elem, bond_len)) = species.element_and_bond_length(host_elem) else {
            if let Some(host) = atoms.get_mut(vs.host_idx) {
                host.flags = host.flags.with(AtomFlags::ACTIVE_SITE);
            }
            continue;
        };

        let p_pos = host_pos + vs.dir * bond_len;

        budget.check_count(atoms.len() + 1)?;
        let p_idx = atoms.len();
        let mut p_atom = Atom::new(
            [p_pos.x, p_pos.y, p_pos.z],
            p_elem,
            Hybridization::Terminal,
            part_id,
            *next_stable_id,
        );
        *next_stable_id = next_stable_id.wrapping_add(1);
        p_atom.flags = AtomFlags::PASSIVANT.with(AtomFlags::SURFACE);
        p_atom.add_bond(vs.host_idx, BondOrder::Single);

        atoms.push(p_atom);
        if let Some(host) = atoms.get_mut(vs.host_idx) {
            host.add_bond(p_idx, BondOrder::Single);
        }
        placed_passivants.push((p_idx, vs.host_idx, bond_len));
        stats.passivants_added += 1;
    }

    // Step 4: Symmetric spherical-projection canting of passivants (reproduces physical
    // canted-dihydride (100):2H relief while keeping every host–passivant bond length exact).
    if !placed_passivants.is_empty() {
        relax_passivant_angles(atoms, part_id, &placed_passivants, budget)?;
    }

    Ok(stats)
}

fn relax_passivant_angles(
    atoms: &mut [Atom],
    part_id: u16,
    passivants: &[(usize, usize, f64)],
    budget: &BuildBudget,
) -> Result<(), MaterializeError> {
    // Only atoms within a padded AABB around the newly placed passivants can ever come within
    // the 2.55 Å canting radius. Stationary host/bulk atoms are indexed once; only the moving
    // passivants are re-hashed each iteration.
    let mut is_moving = vec![false; atoms.len()];
    let mut bb_min = DVec3::splat(f64::INFINITY);
    let mut bb_max = DVec3::splat(f64::NEG_INFINITY);
    let mut max_bond_len = 0.0_f64;
    for &(p_idx, host_idx, bond_len) in passivants {
        if let Some(slot) = is_moving.get_mut(p_idx) {
            *slot = true;
        }
        max_bond_len = max_bond_len.max(bond_len);
        if let Some(pa) = atoms.get(p_idx) {
            let p = pa.position();
            bb_min = bb_min.min(p);
            bb_max = bb_max.max(p);
        }
        if let Some(ha) = atoms.get(host_idx) {
            let h = ha.position();
            bb_min = bb_min.min(h);
            bb_max = bb_max.max(h);
        }
    }
    let pad = DVec3::splat(2.6 + max_bond_len);
    let box_min = bb_min - pad;
    let box_max = bb_max + pad;

    let mut static_grid = SpatialHash::with_capacity(2.6, passivants.len().max(16));
    for (idx, a) in atoms.iter().enumerate() {
        if a.part_id != part_id || is_moving.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let p = a.position();
        if p.x >= box_min.x
            && p.x <= box_max.x
            && p.y >= box_min.y
            && p.y <= box_max.y
            && p.z >= box_min.z
            && p.z <= box_max.z
        {
            static_grid.insert(idx, p);
        }
    }

    let mut deltas = vec![DVec3::ZERO; passivants.len()];

    for _iter in 0..10 {
        budget.check_cancelled()?;
        let mut moving_grid = SpatialHash::with_capacity(2.6, passivants.len() / 2 + 1);
        for &(p_idx, _, _) in passivants {
            if let Some(a) = atoms.get(p_idx) {
                moving_grid.insert(p_idx, a.position());
            }
        }

        let mut max_push = 0.0_f64;
        for (slot, &(p_idx, host_idx, _)) in passivants.iter().enumerate() {
            let Some(pa) = atoms.get(p_idx) else {
                continue;
            };
            let p_pos = pa.position();
            let r_p = pa.element.vdw_radius_angstrom();
            let mut push = DVec3::ZERO;

            let mut accumulate = |other_idx: usize| {
                if other_idx == p_idx || other_idx == host_idx {
                    return;
                }
                let Some(other) = atoms.get(other_idx) else {
                    return;
                };
                // Skip geminal passivant sharing the exact same host atom (fixed tetrahedral H-C-H ~1.78 Å).
                if other.is_bonded_to(host_idx) && other.flags.contains(AtomFlags::PASSIVANT) {
                    return;
                }
                let target_sep = if other.flags.contains(AtomFlags::PASSIVANT) {
                    0.72 * (r_p + other.element.vdw_radius_angstrom())
                } else {
                    0.68 * (r_p + other.element.vdw_radius_angstrom())
                };
                let diff = p_pos - other.position();
                let dist = diff.length();
                if dist > 1e-5 && dist < target_sep {
                    let overlap = target_sep - dist;
                    let weight = if other.flags.contains(AtomFlags::PASSIVANT) {
                        0.45
                    } else {
                        0.75
                    };
                    push += (diff / dist) * (overlap * weight);
                }
            };

            static_grid.for_each_in_radius(p_pos, 2.55, &mut accumulate);
            moving_grid.for_each_in_radius(p_pos, 2.55, &mut accumulate);

            max_push = max_push.max(push.length());
            if let Some(d) = deltas.get_mut(slot) {
                *d = push;
            }
        }

        if max_push < 1e-3 {
            break;
        }

        for (slot, &(p_idx, host_idx, bond_len)) in passivants.iter().enumerate() {
            let push = deltas.get(slot).copied().unwrap_or(DVec3::ZERO);
            if push.length_squared() < 1e-10 {
                continue;
            }
            let (Some(host_pos), Some(cur_pos)) = (
                atoms.get(host_idx).map(Atom::position),
                atoms.get(p_idx).map(Atom::position),
            ) else {
                continue;
            };
            // Clamp step so canting stays smooth and never flips a passivant through its host.
            let clamped = if push.length() > 0.35 {
                push.normalize() * 0.35
            } else {
                push
            };
            let new_dir = (cur_pos + clamped - host_pos)
                .normalize_or((cur_pos - host_pos).normalize_or(DVec3::Z));
            let new_pos = host_pos + new_dir * bond_len;
            if let Some(pa) = atoms.get_mut(p_idx) {
                pa.pos = [new_pos.x, new_pos.y, new_pos.z];
            }
        }
    }
    Ok(())
}

fn resolve_passivant(pos: DVec3, opts: &PassivationOptions) -> Passivant {
    for rule in &opts.regions {
        match &rule.region {
            Some(vol) if vol.contains(pos) => return rule.passivant,
            None => return rule.passivant,
            _ => {}
        }
    }
    opts.default_passivant
}

/// Computes ideal unit directions for `missing` open covalent bonds around a host atom.
fn compute_missing_bond_dirs(hyb: Hybridization, existing: &[DVec3], missing: usize) -> Vec<DVec3> {
    if missing == 0 {
        return Vec::new();
    }
    match hyb {
        Hybridization::Sp => match existing.first() {
            Some(&d0) => vec![-d0],
            None => [DVec3::X, -DVec3::X].into_iter().take(missing).collect(),
        },
        Hybridization::Sp2 => match (existing.first(), existing.get(1)) {
            (Some(&d0), Some(&d1)) => {
                // Bisect exterior of two sp2 bonds in their plane.
                let sum = d0 + d1;
                let dir = if sum.length_squared() > 1e-8 {
                    -sum.normalize()
                } else {
                    any_perpendicular(d0)
                };
                vec![dir]
            }
            (Some(&d0), None) => {
                let perp = any_perpendicular(d0);
                let a = (-0.5 * d0 + (3.0_f64.sqrt() * 0.5) * perp).normalize();
                let b = (-0.5 * d0 - (3.0_f64.sqrt() * 0.5) * perp).normalize();
                [a, b].into_iter().take(missing).collect()
            }
            _ => vec![DVec3::X, DVec3::Y, DVec3::Z]
                .into_iter()
                .take(missing)
                .collect(),
        },
        _ => {
            // Tetrahedral sp3 completion.
            match existing {
                [d0, d1, d2] => {
                    let dir = -(d0 + d1 + d2).normalize_or(DVec3::Z);
                    vec![dir]
                }
                [d0, d1] => {
                    let bisector = -(d0 + d1).normalize_or(any_perpendicular(*d0));
                    let normal = d0.cross(*d1).normalize_or(any_perpendicular(bisector));
                    // Half tetrahedral angle: cos(54.7356°) = 1/sqrt(3), sin = sqrt(2/3).
                    let c = (1.0_f64 / 3.0).sqrt();
                    let s = (2.0_f64 / 3.0).sqrt();
                    let v1 = (bisector * c + normal * s).normalize();
                    let v2 = (bisector * c - normal * s).normalize();
                    [v1, v2].into_iter().take(missing).collect()
                }
                [d0] => {
                    let p1 = any_perpendicular(*d0);
                    let p2 = d0.cross(p1).normalize();
                    // Tetrahedral cone around -d0: cos(70.53°) = 1/3, sin = sqrt(8/9).
                    let axial = -(*d0) * (1.0 / 3.0);
                    let rad = (8.0_f64 / 9.0).sqrt();
                    let dirs = [
                        0.0,
                        2.0 * std::f64::consts::FRAC_PI_3,
                        4.0 * std::f64::consts::FRAC_PI_3,
                    ]
                    .map(|ang| (axial + (p1 * ang.cos() + p2 * ang.sin()) * rad).normalize());
                    dirs.into_iter().take(missing).collect()
                }
                _ => {
                    let t = [
                        DVec3::new(1.0, 1.0, 1.0).normalize(),
                        DVec3::new(1.0, -1.0, -1.0).normalize(),
                        DVec3::new(-1.0, 1.0, -1.0).normalize(),
                        DVec3::new(-1.0, -1.0, 1.0).normalize(),
                    ];
                    t.into_iter().take(missing).collect()
                }
            }
        }
    }
}

fn any_perpendicular(v: DVec3) -> DVec3 {
    let ref_axis = if v.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
    v.cross(ref_axis).normalize_or(DVec3::Z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{CrystalFrame, Motif, materialize_crystal};

    #[test]
    fn toggling_passivation_preserves_base_stable_ids() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let box_vol = VolumeExpr::aabb(DVec3::ZERO, DVec3::splat(7.2));
        let budget = BuildBudget::default();

        let base = materialize_crystal(&frame, &box_vol, 0, 100, &budget).unwrap();
        let base_ids: Vec<u32> = base.iter().map(|a| a.stable_id).collect();

        let mut passivated = base.clone();
        infer_part_bonds(&mut passivated, 0);
        let mut next_id = 10_000;
        let stats = passivate_part(
            &mut passivated,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &budget,
        )
        .unwrap();

        assert!(stats.passivants_added > 0);
        let kept_ids: Vec<u32> = passivated
            .iter()
            .take(base.len())
            .map(|a| a.stable_id)
            .collect();
        assert_eq!(base_ids, kept_ids);
    }

    #[test]
    fn l_shaped_concave_diamond_passivates_without_dangling_valences() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let full = VolumeExpr::aabb(DVec3::ZERO, DVec3::new(10.8, 10.8, 7.2));
        let notch = VolumeExpr::aabb(DVec3::new(5.4, 5.4, -1.0), DVec3::new(12.0, 12.0, 9.0));
        let l_shape = full.difference(notch);
        let budget = BuildBudget::default();

        let mut atoms = materialize_crystal(&frame, &l_shape, 0, 1, &budget).unwrap();
        infer_part_bonds(&mut atoms, 0);
        let mut next_id = 100_000;
        let opts = PassivationOptions {
            reconstruct_100_dimers: true,
            ..PassivationOptions::default()
        };
        let stats = passivate_part(&mut atoms, 0, &opts, &mut next_id, &budget).unwrap();
        assert!(stats.passivants_added > 0);
        for a in &atoms {
            assert_eq!(
                a.bond_count(),
                a.target_valence(),
                "atom {:?} at {:?} had {} bonds vs target {}",
                a.element,
                a.pos,
                a.bond_count(),
                a.target_valence()
            );
        }
    }

    #[test]
    fn passivation_skips_active_sites_and_uses_element_bond_lengths() {
        let mut atoms = vec![
            Atom::new([0.0, 0.0, 0.0], Element::C, Hybridization::Sp3, 0, 1),
            Atom::new([1.43, 0.0, 0.0], Element::O, Hybridization::Sp3, 0, 2),
        ];
        atoms[0].flags = AtomFlags::ACTIVE_SITE;
        infer_part_bonds(&mut atoms, 0);
        let mut next_id = 10;
        let stats = passivate_part(
            &mut atoms,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &BuildBudget::default(),
        )
        .unwrap();
        // Carbon active site remains bare (1 bond to O); Oxygen gets 1 H at O–H bond length (~0.97 Å).
        assert_eq!(atoms[0].bond_count(), 1);
        assert_eq!(atoms[1].bond_count(), 2);
        assert_eq!(stats.passivants_added, 1);
        let h_atom = &atoms[2];
        assert_eq!(h_atom.element, Element::H);
        let oh_len = h_atom.position().distance(atoms[1].position());
        assert!(
            (oh_len - 0.97).abs() < 0.05,
            "unexpected O-H length {oh_len}"
        );
    }

    #[test]
    fn diamond_100_dimer_reconstruction_never_forms_three_membered_rings() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.6), DVec3::new(7.6, 7.6, 3.2));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).unwrap();
        infer_part_bonds(&mut atoms, 0);
        let formed = reconstruct_diamond_100_dimers(&mut atoms, 0, DVec3::new(1.0, 1.0, 0.0));
        assert!(formed > 0, "expected true (100) 2x1 dimers to form");
        for (i, ai) in atoms.iter().enumerate() {
            for b in &ai.bonds {
                if b.order() == BondOrder::Reconstructed {
                    let j = b.target();
                    let aj = &atoms[j];
                    let shared = ai
                        .bonds
                        .iter()
                        .any(|bi| bi.target() != j && aj.is_bonded_to(bi.target()));
                    assert!(
                        !shared,
                        "reconstructed dimer {i}-{j} formed an unphysical 3-membered cyclopropane ring"
                    );
                }
            }
        }
    }

    #[test]
    fn carved_sphere_cavity_in_large_bonded_diamond_passivates_cleanly() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let outer = VolumeExpr::aabb(DVec3::splat(-22.0), DVec3::splat(22.0));
        let sphere = VolumeExpr::Sphere {
            center: DVec3::ZERO,
            radius: 11.0,
        };
        let carved = outer.difference(sphere);
        let budget = BuildBudget::default();

        let mut atoms = materialize_crystal(&frame, &carved, 0, 1, &budget).unwrap();
        assert!(atoms.len() > 10_000, "got {} atoms", atoms.len());
        infer_part_bonds(&mut atoms, 0);
        let mut next_id = u32::try_from(atoms.len() + 10).unwrap();
        let stats = passivate_part(
            &mut atoms,
            0,
            &PassivationOptions::default(),
            &mut next_id,
            &budget,
        )
        .unwrap();
        assert!(stats.concave_clashes_detected > 50);
        assert!(stats.concave_bridges_inserted > 0);
        assert!(stats.passivants_added > 1_000);
        for a in &atoms {
            assert_eq!(
                a.bond_count(),
                a.target_valence(),
                "atom {:?} at {:?} had {} bonds vs target {}",
                a.element,
                a.pos,
                a.bond_count(),
                a.target_valence()
            );
        }
    }
}

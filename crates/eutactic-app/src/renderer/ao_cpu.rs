//! CPU cavity ambient-occlusion, bulk-interior occlusion culling, and perceptual color ramps.

use eutactic_core::{Assembly, Element, SpatialHash};
use glam::DVec3;

use super::RenderStyle;

pub(super) fn part_palette(part_id: u16) -> [f32; 3] {
    match part_id % 6 {
        0 => [0.38, 0.56, 0.74],
        1 => [0.84, 0.62, 0.28],
        2 => [0.36, 0.68, 0.50],
        3 => [0.76, 0.42, 0.48],
        4 => [0.58, 0.48, 0.78],
        _ => [0.66, 0.64, 0.58],
    }
}

/// Returns the exact world-space rendered sphere radius (`Å`) of `elem` under `style`.
#[inline]
pub(super) fn rendered_atom_radius(elem: Element, style: RenderStyle) -> f32 {
    match style {
        RenderStyle::SpaceFilling => elem.vdw_radius_angstrom() as f32,
        RenderStyle::BallAndStick => elem.display_radius_angstrom(),
        RenderStyle::CovalentLattice => 0.21,
    }
}

/// Fast `3.2 Å`-radius bulk-interior seal check used when Live GPU Neural Cavity AO is active
/// (avoids the `5.6 Å` CPU AO neighbor loop on edits while preserving exact `Space-Filling`
/// interior atom culling).
pub(super) fn compute_bulk_interior_only(
    assembly: &Assembly,
    positions: &[DVec3],
    visible_parts: &[bool],
    hide_h: bool,
) -> Vec<bool> {
    let n = assembly.atoms.len().min(positions.len());
    if n == 0 || n > 150_000 {
        return vec![false; n];
    }
    let search_r = 3.2_f64;
    let mut grid = SpatialHash::with_capacity(search_r, n / 4 + 1);
    for (idx, (&p, atom)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && atom.element == Element::H);
        if vis && atom.element != Element::H {
            grid.insert(idx, p);
        }
    }
    let mut bulk_interior = vec![false; n];
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if ai.element == Element::H {
            continue;
        }
        let vis = visible_parts
            .get(usize::from(ai.part_id))
            .copied()
            .unwrap_or(true);
        if !vis {
            continue;
        }
        let ri = ai.element.vdw_radius_angstrom();
        let mut close_heavy: u8 = 0;
        let mut octants: u8 = 0;
        grid.for_each_in_radius(pi, search_r, |j| {
            if j == i {
                return;
            }
            let (Some(&pj), Some(aj)) = (positions.get(j), assembly.atoms.get(j)) else {
                return;
            };
            let d = pj - pi;
            let d2 = d.length_squared();
            if d2 < 0.25 {
                return;
            }
            if d2 <= 2.25 * 2.25 {
                close_heavy = close_heavy.saturating_add(1);
            }
            let seal_r = 0.92 * (ri + aj.element.vdw_radius_angstrom());
            if d2 <= seal_r * seal_r {
                let bit = u8::from(d.x >= 0.0)
                    | (u8::from(d.y >= 0.0) << 1)
                    | (u8::from(d.z >= 0.0) << 2);
                octants |= 1u8 << bit;
            }
        });
        if close_heavy >= 4 && octants == 0xFF {
            bulk_interior[i] = true;
        }
    }
    bulk_interior
}

/// Computes fast spatial-hash baked per-atom cavity Ambient Occlusion (`[0.24, 1.0]`)
/// alongside exact solid-angle bulk-interior occlusion flags for `Space-Filling (vdW)` culling.
///
/// An atom is marked `bulk_interior` only when it is a heavy atom (`element != H`) with
/// `>= 4` heavy covalent first-shell neighbors (`<= 2.25 Å`), all 8 spatial octants sealed by
/// overlapping heavy vdW neighbors (`d <= 0.92 * (r_i + r_j)`), and strong isotropic occlusion
/// (`ao <= 0.45`). Such atoms are hermetically enclosed inside solid vdW shells from every view
/// angle unless revealed by a cutaway plane or non-Space-Filling mode.
pub(super) fn compute_baked_cavity_ao_and_interior(
    assembly: &Assembly,
    positions: &[DVec3],
    visible_parts: &[bool],
    hide_h: bool,
) -> (Vec<f32>, Vec<bool>) {
    let n = assembly.atoms.len().min(positions.len());
    if n == 0 || n > 150_000 {
        return (vec![1.0; n], vec![false; n]);
    }
    let ao_radius = 5.6_f64;
    let ao_r2 = ao_radius * ao_radius;
    let mut grid = SpatialHash::with_capacity(ao_radius, n / 4 + 1);
    for (idx, (&p, atom)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && atom.element == Element::H);
        if vis {
            grid.insert(idx, p);
        }
    }

    let mut ao = vec![1.0_f32; n];
    let mut bulk_interior = vec![false; n];
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(ai.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && ai.element == Element::H);
        if !vis {
            continue;
        }
        let ri = ai.element.vdw_radius_angstrom();
        let is_heavy_i = ai.element != Element::H;
        let mut occ_sum = 0.0_f64;
        let mut occ_vec = DVec3::ZERO;
        let mut close_heavy: u8 = 0;
        let mut octants: u8 = 0;
        grid.for_each_in_radius(pi, ao_radius, |j| {
            if j == i {
                return;
            }
            let (Some(&pj), Some(aj)) = (positions.get(j), assembly.atoms.get(j)) else {
                return;
            };
            let d = pj - pi;
            let d2 = d.length_squared();
            if d2 < 0.25 || d2 > ao_r2 {
                return;
            }
            let dist = d2.sqrt();
            let rj = aj.element.vdw_radius_angstrom();
            let falloff = (1.0 - dist / ao_radius).max(0.0);
            let w = (rj * rj * falloff) / (d2 + 1.4);
            occ_sum += w;
            occ_vec += (d / dist) * w;

            if is_heavy_i && aj.element != Element::H {
                if d2 <= 2.25 * 2.25 {
                    close_heavy = close_heavy.saturating_add(1);
                }
                let seal_r = 0.92 * (ri + rj);
                if dist <= seal_r {
                    let bit = u8::from(d.x >= 0.0)
                        | (u8::from(d.y >= 0.0) << 1)
                        | (u8::from(d.z >= 0.0) << 2);
                    octants |= 1u8 << bit;
                }
            }
        });
        // Cavity occlusion = isotropic density minus exposed-surface bias.
        let cavity = (occ_sum - 0.58 * occ_vec.length()).max(0.0);
        let val = (1.0 / (1.0 + 0.16 * cavity)).clamp(0.24, 1.0) as f32;
        if let Some(slot) = ao.get_mut(i) {
            *slot = val;
        }
        if is_heavy_i
            && close_heavy >= 4
            && octants == 0xFF
            && val <= 0.45
            && let Some(slot) = bulk_interior.get_mut(i)
        {
            *slot = true;
        }
    }
    (ao, bulk_interior)
}

pub(super) fn clearance_color(dist_angstrom: f32) -> [f32; 3] {
    if !dist_angstrom.is_finite() || dist_angstrom > 5.0 {
        [0.42, 0.44, 0.48]
    } else if dist_angstrom < 2.4 {
        [0.92, 0.22, 0.18]
    } else if dist_angstrom < 3.1 {
        [0.92, 0.64, 0.16]
    } else if dist_angstrom <= 4.1 {
        [0.24, 0.74, 0.46]
    } else {
        [0.34, 0.54, 0.78]
    }
}

/// Diverging electrostatic surface-charge ramp: `δ−` (`-0.50 e`, crimson-coral) ↔ neutral
/// (`0.00 e`, light slate) ↔ `δ+` (`+0.50 e`, cobalt blue).
pub(super) fn surface_charge_color(q_e: f32) -> [f32; 3] {
    if !q_e.is_finite() {
        return [0.76, 0.79, 0.84];
    }
    let neutral = [0.76_f32, 0.79, 0.84];
    let t = (q_e.abs() / 0.50).clamp(0.0, 1.0).powf(0.75);
    let end = if q_e < 0.0 {
        [0.92_f32, 0.24, 0.22]
    } else {
        [0.20_f32, 0.48, 0.96]
    };
    [
        neutral[0] + (end[0] - neutral[0]) * t,
        neutral[1] + (end[1] - neutral[1]) * t,
        neutral[2] + (end[2] - neutral[2]) * t,
    ]
}

/// Unified Lattice 4-stop Cryo-to-Thermal perceptual ramp (`#2C3B4E → #2B9EB3 → #EAB348 → #F25C54`).
pub(super) fn heat_ramp(t: f32) -> [f32; 3] {
    crate::theme::LatticeViewportPalette::heat_ramp(t)
}

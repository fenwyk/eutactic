//! Atomic gear-mesh contact envelope scanning, physical stiffness derivation, and audit reporting.

use std::f64::consts::TAU;

use eutactic_core::{Assembly, SpatialHash};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use super::MultibodySimulation;
use super::joints::PartInertia;
use super::spec::{MachineJointSpec, MachineSpec};
use super::{ANGSTROM_TO_M, FS_TO_S};

/// Physical contact verification status for a single [`MachineJointSpec::GearMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GearMeshContactStatus {
    /// Configured deadband engages cleanly right at physical atomic van der Waals contact.
    Calibrated,
    /// Configured deadband engages prematurely before the teeth physically meet (phantom torque
    /// across empty air).
    PhantomGap {
        /// Premature angular gap per flank before real `2.60 Å` vdW contact (`°`).
        premature_deg: f64,
        /// Actual minimum inter-gear atomic distance at configured engagement (`Å`).
        gap_a: f64,
    },
    /// Meshing gears are already closer than the `2.40 Å` hard-clash threshold at rest.
    OverlapAtZero {
        /// Minimum inter-gear atomic distance at rest (`Å`).
        min_dist_a: f64,
    },
    /// Meshing parts never reach within `3.50 Å` across a full `±45°` sweep (placed too far apart).
    NoPhysicalContact {
        /// Closest atomic distance found across the entire sweep (`Å`).
        min_dist_a: f64,
    },
}

/// Periodic 1D atomic van der Waals tooth-contact envelope `[\delta_{\min}(\phi), \delta_{\max}(\phi)]`
/// sampled directly from real atomic coordinates across driver phase `\phi \in [0, period_rad)`.
///
/// Evaluated with `C¹`-continuous periodic Catmull-Rom cubic Hermite interpolation so non-involute
/// nanomechanical gears (90° orthogonal finger gears, bevel/crown gears, cams) maintain exact
/// physical flank contact at every angle with exact analytical chain-rule energy conservation
/// (`r_inst(φ) = r + δ'(φ)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GearMeshContactProfile {
    /// Angular period over driver phase `φ = q_driver - q_carrier` in radians (`> 0`, e.g. `2π`).
    pub period_rad: f64,
    /// Uniformly spaced `(delta_neg_rad, delta_pos_rad)` pairs at `φ_i = i · period_rad / N`.
    /// Free air holds when `delta_neg(φ) <= q_driven - ratio·(q_driver - q_carrier) <= delta_pos(φ)`.
    pub samples: Vec<[f64; 2]>,
}

impl GearMeshContactProfile {
    /// Evaluates `(delta_neg, d_delta_neg_dphi, delta_pos, d_delta_pos_dphi)` at driver phase
    /// `phi_rad` using `C¹`-continuous periodic Catmull-Rom cubic Hermite interpolation.
    #[must_use]
    pub fn evaluate(&self, phi_rad: f64) -> (f64, f64, f64, f64) {
        let n = self.samples.len();
        if n == 0 || !self.period_rad.is_finite() || self.period_rad <= 1.0e-12 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if n < 4 {
            let [dn, dp] = self.samples[0];
            return (dn, 0.0, dp, 0.0);
        }
        let h = self.period_rad / (n as f64);
        let phi_w = phi_rad.rem_euclid(self.period_rad);
        let x = phi_w / h;
        let idx = x.floor();
        let i0 = (idx as usize) % n;
        let u = (x - idx).clamp(0.0, 1.0);
        let im1 = (i0 + n - 1) % n;
        let i1 = (i0 + 1) % n;
        let i2 = (i0 + 2) % n;

        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let inv_h = 1.0 / h;

        let eval_ch = |c: usize| -> (f64, f64) {
            let ym1 = self.samples[im1][c];
            let y0 = self.samples[i0][c];
            let y1 = self.samples[i1][c];
            let y2 = self.samples[i2][c];
            let m0 = 0.5 * (y1 - ym1);
            let m1 = 0.5 * (y2 - y0);
            let val = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;
            let dval = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) * inv_h;
            (val, dval)
        };

        let (d_min, dd_min) = eval_ch(0);
        let (d_max, dd_max) = eval_ch(1);
        (d_min, dd_min, d_max, dd_max)
    }

    /// Peak-to-peak kinematic variation across the contact profile in degrees.
    #[must_use]
    pub fn ripple_deg(&self) -> f64 {
        if self.samples.len() < 2 {
            return 0.0;
        }
        let mut neg_lo = f64::INFINITY;
        let mut neg_hi = f64::NEG_INFINITY;
        let mut pos_lo = f64::INFINITY;
        let mut pos_hi = f64::NEG_INFINITY;
        for &[dn, dp] in &self.samples {
            neg_lo = neg_lo.min(dn);
            neg_hi = neg_hi.max(dn);
            pos_lo = pos_lo.min(dp);
            pos_hi = pos_hi.max(dp);
        }
        ((neg_hi - neg_lo).max(pos_hi - pos_lo)).to_degrees()
    }
}

/// Atomic flank-contact audit & auto-calibration telemetry for a single [`MachineJointSpec::GearMesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GearMeshContactAudit {
    /// Index of the [`MachineJointSpec::GearMesh`] in [`MachineSpec::joints`].
    pub joint_index: usize,
    /// Plain-language mesh label.
    pub name: String,
    /// Driver assembly part ID.
    pub driver_part_id: u16,
    /// Driven assembly part ID.
    pub driven_part_id: u16,
    /// Currently configured full backlash deadband (`rad`).
    pub configured_backlash_rad: f64,
    /// Atom-derived full backlash deadband at `contact_dist_a` (`rad`).
    pub calibrated_backlash_rad: f64,
    /// Atom-derived deadband midpoint phase offset (`rad`).
    pub calibrated_phase_offset_rad: f64,
    /// Atom-derived periodic phase-resolved contact profile, when measurable across a full period.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_profile: Option<GearMeshContactProfile>,
    /// Target physical H–H van der Waals flank contact distance (`Å`, `2.45 Å` = `2·r_vdw(H) + 0.05 Å`).
    pub contact_dist_a: f64,
    /// Actual minimum atomic distance between the meshing gears at configured engagement (`Å`).
    pub gap_at_configured_engagement_a: f64,
    /// Premature engagement angle per flank (`°`, `> 1.5°` flags a phantom gap).
    pub premature_engagement_deg: f64,
    /// Overall contact status.
    pub status: GearMeshContactStatus,
}

/// Target H–H van der Waals flank-contact onset distance (`Å`) used for atomic gear-mesh
/// calibration (`2.40 Å` = exact `2 × r_vdw(H)` physical van der Waals diameter of hydrogen,
/// initiating repulsive Pauli contact so elastic compression under driving torque settles onto
/// `~2.34–2.40 Å` crisp visual tangent contact while staying strictly above the `1.69 Å` H–H
/// hard-clash and `2.19 Å` H–H tight-clearance DRC thresholds).
pub const GEAR_MESH_CONTACT_DIST_A: f64 = 2.40;

/// Extracts a rotational joint's `(part_id, axis_origin, axis_dir)` if it is a revolute-family DOF.
fn revolute_joint_axis(joint: &MachineJointSpec) -> Option<(u16, DVec3, DVec3)> {
    match joint {
        MachineJointSpec::RevoluteBearing {
            part_id,
            axis_origin_a,
            axis_dir,
            ..
        }
        | MachineJointSpec::HelicalScrew {
            part_id,
            axis_origin_a,
            axis_dir,
            ..
        } => Some((
            *part_id,
            DVec3::from_array(*axis_origin_a),
            DVec3::from_array(*axis_dir).normalize_or(DVec3::Z),
        )),
        MachineJointSpec::CompliantFlexure {
            part_id,
            axis_origin_a,
            axis_dir,
            is_rotational: true,
            ..
        } => Some((
            *part_id,
            DVec3::from_array(*axis_origin_a),
            DVec3::from_array(*axis_dir).normalize_or(DVec3::Z),
        )),
        _ => None,
    }
}

/// Swept-cylinder bounds of a part around `(origin, axis)` used to cull non-meshing interior atoms.
struct SweptCylinderBounds {
    origin: DVec3,
    axis: DVec3,
    r_max: f64,
    z_min: f64,
    z_max: f64,
}

impl SweptCylinderBounds {
    fn from_points(pts: &[DVec3], origin: DVec3, axis: DVec3) -> Self {
        let mut r_max = 0.0_f64;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &p in pts {
            let rel = p - origin;
            let z = rel.dot(axis);
            let r = (rel - axis * z).length();
            r_max = r_max.max(r);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        if !z_min.is_finite() {
            z_min = 0.0;
            z_max = 0.0;
        }
        Self {
            origin,
            axis,
            r_max,
            z_min,
            z_max,
        }
    }

    /// Lower bound on Euclidean distance from point `p` to the swept cylinder surface/volume.
    fn distance_to_point(&self, p: DVec3) -> f64 {
        let rel = p - self.origin;
        let z = rel.dot(self.axis);
        let r = (rel - self.axis * z).length();
        let dz = if z < self.z_min {
            self.z_min - z
        } else if z > self.z_max {
            z - self.z_max
        } else {
            0.0
        };
        let dr = (r - self.r_max).max(0.0);
        dr.hypot(dz)
    }

    /// Conservative check whether a point's swept circle around `other_orig/other_axis` can ever
    /// come within `pad` Å of `self`.
    fn swept_circle_may_approach(
        &self,
        p: DVec3,
        other_orig: DVec3,
        other_axis: DVec3,
        pad: f64,
    ) -> bool {
        let rel = p - other_orig;
        let z = rel.dot(other_axis);
        let ring_center = other_orig + other_axis * z;
        let ring_r = (rel - other_axis * z).length();
        // Distance from ring center to `self`'s swept cylinder minus `ring_r` is a strict lower bound.
        self.distance_to_point(ring_center) - ring_r <= pad
    }
}

/// Fast exact minimum Euclidean distance between two rotated atom subsets using a `SpatialHash`.
fn min_pair_distance_hashed(pts_a: &[DVec3], pts_b: &[DVec3], search_cap_a: f64) -> f64 {
    if pts_a.is_empty() || pts_b.is_empty() {
        return f64::INFINITY;
    }
    let (small, large) = if pts_a.len() <= pts_b.len() {
        (pts_a, pts_b)
    } else {
        (pts_b, pts_a)
    };
    let mut best_d2 = f64::INFINITY;
    if small.len() * large.len() <= 24_000 {
        for &pa in small {
            for &pb in large {
                let d2 = pa.distance_squared(pb);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        return best_d2.sqrt();
    }
    let mut grid = SpatialHash::new(search_cap_a.max(3.5));
    for (idx, &p) in large.iter().enumerate() {
        grid.insert(idx, p);
    }
    for &pa in small {
        let cur_r = best_d2.sqrt().min(search_cap_a);
        grid.for_each_in_radius(pa, cur_r, |j| {
            let d2 = pa.distance_squared(large[j]);
            if d2 < best_d2 {
                best_d2 = d2;
            }
        });
    }
    if best_d2.is_finite() {
        best_d2.sqrt()
    } else {
        // Fallback exact brute scan if all pairs exceeded `search_cap_a`.
        for &pa in small {
            for &pb in large {
                let d2 = pa.distance_squared(pb);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        best_d2.sqrt()
    }
}

/// Rotates `pts` around `(origin, axis)` by `angle_rad` and keeps only points whose distance to
/// `other_bounds` is within `pad` Å.
fn rotate_and_filter(
    pts: &[DVec3],
    origin: DVec3,
    axis: DVec3,
    angle_rad: f64,
    other_bounds: &SweptCylinderBounds,
    pad: f64,
) -> Vec<DVec3> {
    let q = DQuat::from_axis_angle(axis, angle_rad);
    let mut out = Vec::with_capacity(pts.len() / 2 + 16);
    for &p in pts {
        let rp = origin + q * (p - origin);
        if other_bounds.distance_to_point(rp) <= pad {
            out.push(rp);
        }
    }
    out
}

/// Lightweight revolute-axis descriptor for atomic mesh contact scanning.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RevoluteAxisRef {
    pub part_id: u16,
    pub origin: DVec3,
    pub axis: DVec3,
}

/// Measures the exact signed contact angle `(delta_neg_rad, delta_pos_rad)` where two rotational
/// parts first reach `contact_dist_a` (`Å`) across `phase_samples` driver angles.
///
/// Returns `Some((delta_neg_rad, delta_pos_rad, min_dist_at_zero_a, min_dist_any_a))`.
pub(crate) fn scan_rotational_mesh_contact(
    assembly: &Assembly,
    driver: RevoluteAxisRef,
    driven: RevoluteAxisRef,
    ratio: f64,
    contact_dist_a: f64,
    phase_samples: usize,
) -> Option<(f64, f64, f64, f64)> {
    let (driver_part, driver_orig, driver_axis) = (driver.part_id, driver.origin, driver.axis);
    let (driven_part, driven_orig, driven_axis) = (driven.part_id, driven.origin, driven.axis);
    let raw_a: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driver_part)
        .map(eutactic_core::Atom::position)
        .collect();
    let raw_b: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driven_part)
        .map(eutactic_core::Atom::position)
        .collect();
    if raw_a.is_empty() || raw_b.is_empty() {
        return None;
    }

    let bounds_a = SweptCylinderBounds::from_points(&raw_a, driver_orig, driver_axis);
    let bounds_b = SweptCylinderBounds::from_points(&raw_b, driven_orig, driven_axis);
    let pad = 6.0;
    let cand_a: Vec<DVec3> = raw_a
        .iter()
        .copied()
        .filter(|&p| bounds_b.swept_circle_may_approach(p, driver_orig, driver_axis, pad))
        .collect();
    let cand_b: Vec<DVec3> = raw_b
        .iter()
        .copied()
        .filter(|&p| bounds_a.swept_circle_may_approach(p, driven_orig, driven_axis, pad))
        .collect();
    if cand_a.is_empty() || cand_b.is_empty() {
        return Some((0.0, 0.0, f64::INFINITY, f64::INFINITY));
    }

    let eval_dist = |q_driver: f64, q_driven: f64| -> f64 {
        let rot_a = rotate_and_filter(&cand_a, driver_orig, driver_axis, q_driver, &bounds_b, pad);
        let rot_b = rotate_and_filter(&cand_b, driven_orig, driven_axis, q_driven, &bounds_a, pad);
        min_pair_distance_hashed(&rot_a, &rot_b, 8.0)
    };

    let min_at_zero = eval_dist(0.0, 0.0);
    let mut min_any = min_at_zero;

    let max_sweep_rad = 45.0_f64.to_radians();
    let coarse_step_rad = 1.5_f64.to_radians();
    let n_coarse = (max_sweep_rad / coarse_step_rad).ceil() as usize;

    let find_dir_contact = |theta_d: f64, sign: f64, min_seen: &mut f64| -> Option<f64> {
        let base_driven = ratio * theta_d;
        let d0 = eval_dist(theta_d, base_driven);
        *min_seen = min_seen.min(d0);
        if d0 <= contact_dist_a {
            return Some(0.0);
        }
        let mut prev_delta = 0.0;
        for s in 1..=n_coarse {
            let delta = sign * (s as f64) * coarse_step_rad;
            let d = eval_dist(theta_d, base_driven + delta);
            *min_seen = min_seen.min(d);
            if d <= contact_dist_a {
                // Bisect `[prev_delta, delta]` to `< 0.002°` accuracy.
                let mut lo = prev_delta;
                let mut hi = delta;
                for _ in 0..11 {
                    let mid = 0.5 * (lo + hi);
                    let dm = eval_dist(theta_d, base_driven + mid);
                    *min_seen = min_seen.min(dm);
                    if dm > contact_dist_a {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(lo);
            }
            prev_delta = delta;
        }
        None
    };

    let n_phases = phase_samples.max(1);
    let phase_span = 40.0_f64.to_radians();
    let mut best_pos = f64::INFINITY;
    let mut best_neg = f64::NEG_INFINITY;
    let mut found_pos = false;
    let mut found_neg = false;

    for p_idx in 0..n_phases {
        let theta_d = if n_phases == 1 {
            0.0
        } else {
            phase_span * (p_idx as f64) / (n_phases as f64)
        };
        if let Some(dp) = find_dir_contact(theta_d, 1.0, &mut min_any) {
            best_pos = best_pos.min(dp);
            found_pos = true;
        }
        if let Some(dn) = find_dir_contact(theta_d, -1.0, &mut min_any) {
            best_neg = best_neg.max(dn);
            found_neg = true;
        }
    }

    if !found_pos && !found_neg {
        return Some((0.0, 0.0, min_at_zero, min_any));
    }
    let delta_pos = if found_pos { best_pos.max(0.0) } else { 0.0 };
    let delta_neg = if found_neg { best_neg.min(0.0) } else { 0.0 };
    Some((delta_neg, delta_pos, min_at_zero, min_any))
}

/// Scans a full periodic `[\delta_{\min}(\phi), \delta_{\max}(\phi)]` atomic contact profile
/// across `n_samples` uniform driver phases in `[0, TAU)` using warm-started bracket bisection.
///
/// Returns `Some((delta_neg_mean, delta_pos_mean, min_at_zero, min_any, profile_opt))`.
fn scan_rotational_mesh_profile(
    assembly: &Assembly,
    driver: RevoluteAxisRef,
    driven: RevoluteAxisRef,
    ratio: f64,
    contact_dist_a: f64,
    n_samples: usize,
) -> Option<(f64, f64, f64, f64, Option<GearMeshContactProfile>)> {
    let (driver_part, driver_orig, driver_axis) = (driver.part_id, driver.origin, driver.axis);
    let (driven_part, driven_orig, driven_axis) = (driven.part_id, driven.origin, driven.axis);
    let raw_a: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driver_part)
        .map(eutactic_core::Atom::position)
        .collect();
    let raw_b: Vec<DVec3> = assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == driven_part)
        .map(eutactic_core::Atom::position)
        .collect();
    if raw_a.is_empty() || raw_b.is_empty() {
        return None;
    }

    let bounds_a = SweptCylinderBounds::from_points(&raw_a, driver_orig, driver_axis);
    let bounds_b = SweptCylinderBounds::from_points(&raw_b, driven_orig, driven_axis);
    let pad = 6.0;
    let cand_a: Vec<DVec3> = raw_a
        .iter()
        .copied()
        .filter(|&p| bounds_b.swept_circle_may_approach(p, driver_orig, driver_axis, pad))
        .collect();
    let cand_b: Vec<DVec3> = raw_b
        .iter()
        .copied()
        .filter(|&p| bounds_a.swept_circle_may_approach(p, driven_orig, driven_axis, pad))
        .collect();
    if cand_a.is_empty() || cand_b.is_empty() {
        return Some((0.0, 0.0, f64::INFINITY, f64::INFINITY, None));
    }

    let eval_dist = |q_driver: f64, q_driven: f64| -> f64 {
        let rot_a = rotate_and_filter(&cand_a, driver_orig, driver_axis, q_driver, &bounds_b, pad);
        let rot_b = rotate_and_filter(&cand_b, driven_orig, driven_axis, q_driven, &bounds_a, pad);
        min_pair_distance_hashed(&rot_a, &rot_b, 8.0)
    };

    let min_at_zero = eval_dist(0.0, 0.0);
    let mut min_any = min_at_zero;

    let max_sweep_rad = 45.0_f64.to_radians();
    let coarse_step_rad = 1.5_f64.to_radians();
    let n_coarse = (max_sweep_rad / coarse_step_rad).ceil() as usize;
    let warm_half_rad = 2.2_f64.to_radians();

    let bisect_contact =
        |theta_d: f64, mut lo: f64, mut hi: f64, iters: usize, min_seen: &mut f64| -> f64 {
            let base_driven = ratio * theta_d;
            for _ in 0..iters {
                let mid = 0.5 * (lo + hi);
                let dm = eval_dist(theta_d, base_driven + mid);
                *min_seen = min_seen.min(dm);
                if dm > contact_dist_a {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

    let find_dir_contact =
        |theta_d: f64, sign: f64, warm_hint: Option<f64>, min_seen: &mut f64| -> Option<f64> {
            let base_driven = ratio * theta_d;
            // Fast warm-started bracket around the previous phase's contact angle (`~11` evals vs `~20`).
            if let Some(hint) = warm_hint
                && hint.abs() > 1.0e-4
            {
                let inner = if sign > 0.0 {
                    (hint - warm_half_rad).max(0.0)
                } else {
                    (hint + warm_half_rad).min(0.0)
                };
                let outer = hint + sign * warm_half_rad;
                let d_in = eval_dist(theta_d, base_driven + inner);
                let d_out = eval_dist(theta_d, base_driven + outer);
                *min_seen = min_seen.min(d_in).min(d_out);
                if d_in > contact_dist_a && d_out <= contact_dist_a {
                    return Some(bisect_contact(theta_d, inner, outer, 10, min_seen));
                }
            }
            let d0 = eval_dist(theta_d, base_driven);
            *min_seen = min_seen.min(d0);
            if d0 <= contact_dist_a {
                return Some(0.0);
            }
            let mut prev_delta = 0.0;
            for s in 1..=n_coarse {
                let delta = sign * (s as f64) * coarse_step_rad;
                let d = eval_dist(theta_d, base_driven + delta);
                *min_seen = min_seen.min(d);
                if d <= contact_dist_a {
                    return Some(bisect_contact(theta_d, prev_delta, delta, 11, min_seen));
                }
                prev_delta = delta;
            }
            None
        };

    let n = n_samples.max(1);
    if n < 4 {
        let dp = find_dir_contact(0.0, 1.0, None, &mut min_any);
        let dn = find_dir_contact(0.0, -1.0, None, &mut min_any);
        return Some((
            dn.unwrap_or(0.0).min(0.0),
            dp.unwrap_or(0.0).max(0.0),
            min_at_zero,
            min_any,
            None,
        ));
    }

    // Verify `TAU`-periodicity before sampling the full closed periodic profile (`delta(0) ≈ delta(TAU)`).
    let dn0 = find_dir_contact(0.0, -1.0, None, &mut min_any);
    let dp0 = find_dir_contact(0.0, 1.0, None, &mut min_any);
    let dn_end = find_dir_contact(TAU, -1.0, dn0, &mut min_any);
    let dp_end = find_dir_contact(TAU, 1.0, dp0, &mut min_any);
    let is_tau_periodic = match (dn0, dn_end, dp0, dp_end) {
        (Some(a0), Some(a1), Some(b0), Some(b1)) => {
            (a0 - a1).abs() < 0.25_f64.to_radians() && (b0 - b1).abs() < 0.25_f64.to_radians()
        }
        _ => false,
    };

    if !is_tau_periodic {
        // Fallback to multi-phase scalar envelope if `ratio * 2π` is not a driven-gear symmetry.
        let (dn, dp, m0, ma) =
            scan_rotational_mesh_contact(assembly, driver, driven, ratio, contact_dist_a, 12)?;
        return Some((dn, dp, m0, ma, None));
    }

    let mut samples = Vec::with_capacity(n);
    let mut prev_neg = dn0;
    let mut prev_pos = dp0;
    let mut sum_neg = 0.0;
    let mut sum_pos = 0.0;
    let mut all_valid = true;

    for i in 0..n {
        let (dn_opt, dp_opt) = if i == 0 {
            (dn0, dp0)
        } else {
            let theta_d = TAU * (i as f64) / (n as f64);
            (
                find_dir_contact(theta_d, -1.0, prev_neg, &mut min_any),
                find_dir_contact(theta_d, 1.0, prev_pos, &mut min_any),
            )
        };
        if let (Some(dn), Some(dp)) = (dn_opt, dp_opt) {
            let dn_c = dn.min(0.0);
            let dp_c = dp.max(0.0);
            samples.push([dn_c, dp_c]);
            prev_neg = Some(dn_c);
            prev_pos = Some(dp_c);
            sum_neg += dn_c;
            sum_pos += dp_c;
        } else {
            all_valid = false;
            break;
        }
    }

    if all_valid && samples.len() == n {
        let mean_neg = sum_neg / (n as f64);
        let mean_pos = sum_pos / (n as f64);
        let profile = GearMeshContactProfile {
            period_rad: TAU,
            samples,
        };
        Some((mean_neg, mean_pos, min_at_zero, min_any, Some(profile)))
    } else {
        let (dn, dp, m0, ma) =
            scan_rotational_mesh_contact(assembly, driver, driven, ratio, contact_dist_a, 12)?;
        Some((dn, dp, m0, ma, None))
    }
}

/// Derives physical diamondoid tooth-contact torsional stiffness (`k_t = k_lin · R_mesh²` at
/// `k_lin ≈ 120 N/m` repulsive Pauli wall) and critical impact damping (`ζ ≈ 0.65`) directly from
/// the driven gear's atomic outer radius and rigid-body moment of inertia (capped cleanly for
/// symplectic stability at `spec.dt_fs`).
pub(super) fn derive_physical_mesh_stiffness_and_damping(
    assembly: &Assembly,
    spec: &MachineSpec,
    inertias: &[PartInertia],
    mesh_joint_idx: usize,
) -> (Option<f64>, Option<f64>) {
    let Some(MachineJointSpec::GearMesh {
        driving_joint,
        driven_joint,
        ..
    }) = spec.joints.get(mesh_joint_idx)
    else {
        return (None, None);
    };
    let Some(drn_spec) = spec.joints.get(*driven_joint) else {
        return (None, None);
    };
    let Some((drn_pid, drn_orig, drn_axis)) = revolute_joint_axis(drn_spec) else {
        return (None, None);
    };
    let Some(i_drn_rec) = inertias.get(usize::from(drn_pid)) else {
        return (None, None);
    };
    let i_drn = i_drn_rec.moment_about_axis(drn_orig.to_array(), drn_axis.to_array());
    let i_eff = if let Some(drv_idx) = *driving_joint
        && let Some(drv_spec) = spec.joints.get(drv_idx)
        && let Some((drv_pid, drv_orig, drv_axis)) = revolute_joint_axis(drv_spec)
        && let Some(i_drv_rec) = inertias.get(usize::from(drv_pid))
    {
        let i_drv = i_drv_rec.moment_about_axis(drv_orig.to_array(), drv_axis.to_array());
        (i_drn * i_drv) / (i_drn + i_drv).max(1.0e-44)
    } else {
        i_drn
    };
    if i_eff <= 1.0e-44 {
        return (None, None);
    }
    let mut r_max_a = 0.0_f64;
    for a in &assembly.atoms {
        if a.part_id == drn_pid {
            let rel = a.position() - drn_orig;
            let r = (rel - drn_axis * rel.dot(drn_axis)).length();
            r_max_a = r_max_a.max(r);
        }
    }
    if r_max_a < 1.0 {
        return (None, None);
    }
    let r_mesh_m = 0.90 * r_max_a * ANGSTROM_TO_M;
    let k_raw = 120.0 * r_mesh_m * r_mesh_m;
    // Cap stiffness so symplectic Verlet keeps >= 25 steps per oscillation period (`ω_n · dt <= 0.25`).
    let dt_s = (spec.dt_fs * FS_TO_S).max(1.0e-16);
    let omega_cap = 0.25 / dt_s;
    let k_max_stable = i_eff * omega_cap * omega_cap;
    let k = k_raw.min(k_max_stable);
    // Critical contact damping (`ζ = 0.65`) damps backlash impact cleanly without overshooting.
    let c = 2.0 * 0.65 * (k * i_eff).sqrt();
    (Some(k), Some(c))
}

/// Audits every [`MachineJointSpec::GearMesh`] in `spec` against the real atomic coordinates of
/// `assembly`, measuring exact physical flank-contact deadbands and detecting phantom torque
/// across empty air.
#[must_use]
pub fn audit_gear_mesh_contacts(
    assembly: &Assembly,
    spec: &MachineSpec,
) -> Vec<GearMeshContactAudit> {
    let mut out = Vec::new();
    for (j_idx, joint) in spec.joints.iter().enumerate() {
        let MachineJointSpec::GearMesh {
            name,
            driving_joint,
            driven_joint,
            carrier_joint,
            ratio,
            phase_offset_rad,
            backlash_rad,
            contact_profile,
            ..
        } = joint
        else {
            continue;
        };
        // Skip fixed-ring epicyclic meshes without an explicit driving joint part reference.
        let Some(drv_idx) = *driving_joint else {
            continue;
        };
        let (Some(drv_spec), Some(drn_spec)) =
            (spec.joints.get(drv_idx), spec.joints.get(*driven_joint))
        else {
            continue;
        };
        let (Some((drv_pid, drv_orig, drv_axis)), Some((drn_pid, drn_orig, drn_axis))) =
            (revolute_joint_axis(drv_spec), revolute_joint_axis(drn_spec))
        else {
            continue;
        };

        // For stationary-axis gears (orthogonal, spur, crown, bevel) sample a full 144-point
        // `2.5°`-resolution periodic atomic contact envelope across 360°; for planetary carrier
        // meshes use single-phase evaluation in the zero-carrier reference pose.
        let n_samples = if carrier_joint.is_some() { 1 } else { 144 };
        let Some((delta_neg, delta_pos, min_at_zero, min_any, calibrated_profile)) =
            scan_rotational_mesh_profile(
                assembly,
                RevoluteAxisRef {
                    part_id: drv_pid,
                    origin: drv_orig,
                    axis: drv_axis,
                },
                RevoluteAxisRef {
                    part_id: drn_pid,
                    origin: drn_orig,
                    axis: drn_axis,
                },
                *ratio,
                GEAR_MESH_CONTACT_DIST_A,
                n_samples,
            )
        else {
            continue;
        };

        let calibrated_phase_offset_rad = 0.5 * (delta_pos + delta_neg);
        let calibrated_backlash_rad = (delta_pos - delta_neg).max(0.0);
        let configured_backlash_rad = backlash_rad.max(0.0);

        // Measure actual atomic gap at the configured engagement angle (`q_driver = 0`).
        let (cfg_neg, cfg_pos) = if let Some(prof) = contact_profile
            && prof.samples.len() >= 4
        {
            let (d_min, _, d_max, _) = prof.evaluate(0.0);
            (d_min, d_max)
        } else {
            let half_cfg = 0.5 * configured_backlash_rad;
            (*phase_offset_rad - half_cfg, *phase_offset_rad + half_cfg)
        };
        let eval_cfg_gap = |q_drn: f64| -> f64 {
            let pts_a: Vec<DVec3> = assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == drv_pid)
                .map(eutactic_core::Atom::position)
                .collect();
            let q = DQuat::from_axis_angle(drn_axis, q_drn);
            let pts_b: Vec<DVec3> = assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == drn_pid)
                .map(|a| drn_orig + q * (a.position() - drn_orig))
                .collect();
            min_pair_distance_hashed(&pts_a, &pts_b, 8.0)
        };
        let gap_pos = eval_cfg_gap(cfg_pos);
        let gap_neg = eval_cfg_gap(cfg_neg);
        let gap_at_configured_engagement_a = gap_pos.max(gap_neg);
        let scalar_premature_deg =
            (0.5 * (calibrated_backlash_rad - configured_backlash_rad).max(0.0)).to_degrees();
        // If the real gear has significant non-involute kinematic ripple (`> 1.5°`) and no
        // phase-resolved `contact_profile` is attached, flag it as a PhantomGap so Auto-Fit
        // upgrades the mesh from a constant scalar deadband to the exact periodic profile.
        let unprofiled_ripple_deg = if contact_profile.is_none() {
            calibrated_profile
                .as_ref()
                .map_or(0.0, GearMeshContactProfile::ripple_deg)
        } else {
            0.0
        };
        let premature_engagement_deg = scalar_premature_deg.max(unprofiled_ripple_deg);

        let status = if min_any > 3.50 {
            GearMeshContactStatus::NoPhysicalContact {
                min_dist_a: min_any,
            }
        } else if min_at_zero < 2.20 {
            GearMeshContactStatus::OverlapAtZero {
                min_dist_a: min_at_zero,
            }
        } else if premature_engagement_deg > 1.5 {
            GearMeshContactStatus::PhantomGap {
                premature_deg: premature_engagement_deg,
                gap_a: gap_at_configured_engagement_a,
            }
        } else {
            GearMeshContactStatus::Calibrated
        };

        out.push(GearMeshContactAudit {
            joint_index: j_idx,
            name: name.clone(),
            driver_part_id: drv_pid,
            driven_part_id: drn_pid,
            configured_backlash_rad,
            calibrated_backlash_rad,
            calibrated_phase_offset_rad,
            calibrated_profile,
            contact_dist_a: GEAR_MESH_CONTACT_DIST_A,
            gap_at_configured_engagement_a,
            premature_engagement_deg,
            status,
        });
    }
    out
}

impl MultibodySimulation {
    /// Audits every [`MachineJointSpec::GearMesh`] in the active machine against `assembly`.
    #[must_use]
    pub fn audit_gear_meshes(&self, assembly: &Assembly) -> Vec<GearMeshContactAudit> {
        audit_gear_mesh_contacts(assembly, &self.spec)
    }

    /// Calibrates every [`MachineJointSpec::GearMesh`] deadband directly from `assembly`'s real
    /// atomic coordinates and re-bases First-Law energy accounting cleanly.
    pub fn calibrate_gear_meshes(&mut self, assembly: &Assembly) -> Vec<GearMeshContactAudit> {
        let audits = self.spec.calibrate_gear_meshes(assembly);
        self.evaluate_forces();
        let e_now = self.kinetic_energy_j() + self.potential_j;
        self.initial_mech_j =
            e_now - (self.drive_work_j - self.bath_heat_j - self.mesh_damping_heat_j);
        self.energy_scale_j = self.energy_scale_j.max(e_now.abs());
        audits
    }
}

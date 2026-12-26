//! Analytic half-space and SDF crystal clipping volumes (`VolumeExpr`).
//!
//! Crystal shapes are clipped directly against exact `f64` inequalities and analytical
//! primitives rather than polygon-mesh BSP CSG, avoiding floating-point coplanar-triangle
//! failures on crystallographic unit vectors.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Axis-aligned bounding box in Ångströms (`Å`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    /// Minimum corner.
    pub min: DVec3,
    /// Maximum corner.
    pub max: DVec3,
}

impl Aabb {
    /// Creates an AABB from explicit min/max corners.
    #[must_use]
    pub const fn new(min: DVec3, max: DVec3) -> Self {
        Self { min, max }
    }

    /// Returns the union of two bounding boxes.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Returns the intersection of two bounding boxes, or `None` if disjoint.
    #[must_use]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        if min.x <= max.x && min.y <= max.y && min.z <= max.z {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// Expands the box uniformly in every direction by `margin`.
    #[must_use]
    pub fn expand(self, margin: f64) -> Self {
        Self {
            min: self.min - DVec3::splat(margin),
            max: self.max + DVec3::splat(margin),
        }
    }

    /// Returns the box center.
    #[must_use]
    pub fn center(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    /// Returns the box side lengths.
    #[must_use]
    pub fn size(self) -> DVec3 {
        (self.max - self.min).max(DVec3::ZERO)
    }

    /// Volume in cubic Ångströms (`Å³`).
    #[must_use]
    pub fn volume(self) -> f64 {
        let s = self.size();
        s.x * s.y * s.z
    }

    /// All 8 corner points of this bounding box.
    #[must_use]
    pub const fn corners(self) -> [DVec3; 8] {
        [
            DVec3::new(self.min.x, self.min.y, self.min.z),
            DVec3::new(self.max.x, self.min.y, self.min.z),
            DVec3::new(self.min.x, self.max.y, self.min.z),
            DVec3::new(self.max.x, self.max.y, self.min.z),
            DVec3::new(self.min.x, self.min.y, self.max.z),
            DVec3::new(self.max.x, self.min.y, self.max.z),
            DVec3::new(self.min.x, self.max.y, self.max.z),
            DVec3::new(self.max.x, self.max.y, self.max.z),
        ]
    }
}

/// Errors produced when materializing crystal lattices or nanotubes into atoms.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MaterializeError {
    /// Attempted to fill an unbounded / semi-infinite volume without an explicit clip box.
    #[error("Cannot fill an unbounded volume; intersect it with a finite bounding region first.")]
    UnboundedVolume,
    /// Estimated or actual atom count exceeded the configured circuit-breaker budget.
    #[error("Atom count ({estimated}) exceeds the safety limit of {max_atoms} atoms.")]
    AtomBudgetExceeded {
        /// Estimated or reached atom count.
        estimated: usize,
        /// Configured budget ceiling.
        max_atoms: usize,
    },
    /// Background build was cancelled by a newer user edit.
    #[error("Build cancelled by a newer edit.")]
    Cancelled,
    /// Invalid geometric or crystallographic parameters.
    #[error("Invalid design parameters: {0}")]
    InvalidParameters(String),
}

/// Analytic CSG volume expression evaluated directly in `f64` real space (`Å`).
///
/// Signed distance convention: `<= 0.0` is inside the solid, `> 0.0` is outside.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VolumeExpr {
    /// Unbounded half-space `{ p : unit_normal · p <= offset }`.
    HalfSpace {
        /// Outward unit normal vector.
        normal: DVec3,
        /// Signed plane offset along `normal` in Ångströms.
        offset: f64,
    },
    /// Axis-aligned box `[min, max]`.
    Box {
        /// Minimum corner in Ångströms.
        min: DVec3,
        /// Maximum corner in Ångströms.
        max: DVec3,
    },
    /// Finite cylinder centered at `center` along unit vector `axis`.
    Cylinder {
        /// Center point in Ångströms.
        center: DVec3,
        /// Unit cylinder axis.
        axis: DVec3,
        /// Outer radius in Ångströms.
        radius: f64,
        /// Half-length along `axis` in Ångströms.
        half_length: f64,
    },
    /// Hollow cylindrical tube centered at `center` along unit vector `axis`.
    Tube {
        /// Center point in Ångströms.
        center: DVec3,
        /// Unit tube axis.
        axis: DVec3,
        /// Inner bore radius in Ångströms.
        inner_radius: f64,
        /// Outer wall radius in Ångströms.
        outer_radius: f64,
        /// Half-length along `axis` in Ångströms.
        half_length: f64,
    },
    /// Solid sphere.
    Sphere {
        /// Center in Ångströms.
        center: DVec3,
        /// Radius in Ångströms.
        radius: f64,
    },
    /// Finite tapered frustum / cone centered at `center` along unit vector `axis`.
    Cone {
        /// Center point in Ångströms (midpoint between base at `-half_length` and top at `+half_length`).
        center: DVec3,
        /// Unit cone axis pointing from base toward top.
        axis: DVec3,
        /// Radius at `-half_length` in Ångströms.
        base_radius: f64,
        /// Radius at `+half_length` in Ångströms (`0.0` for a pointed cone).
        top_radius: f64,
        /// Half-length along `axis` in Ångströms.
        half_length: f64,
    },
    /// Set union (`min(sd_a, sd_b)`).
    Union(Box<VolumeExpr>, Box<VolumeExpr>),
    /// Polynomial smooth fillet union (`smin(sd_a, sd_b, k)` with blend radius `k` in Ångströms).
    SmoothUnion {
        /// First child volume.
        a: Box<VolumeExpr>,
        /// Second child volume.
        b: Box<VolumeExpr>,
        /// Fillet smoothing radius `k` in Ångströms (`<= 0` degenerates to sharp `Union`).
        k: f64,
    },
    /// Set intersection (`max(sd_a, sd_b)`).
    Intersect(Box<VolumeExpr>, Box<VolumeExpr>),
    /// Set difference `a \ b` (`max(sd_a, -sd_b)`).
    Difference(Box<VolumeExpr>, Box<VolumeExpr>),
    /// Rigidly transformed child volume.
    Transform {
        /// Inner volume expression.
        inner: Box<VolumeExpr>,
        /// Translation in Ångströms.
        translation: DVec3,
        /// Orientation quaternion.
        rotation: DQuat,
    },
}

impl VolumeExpr {
    /// Convenience constructor for an axis-aligned box.
    #[must_use]
    pub fn aabb(min: DVec3, max: DVec3) -> Self {
        Self::Box { min, max }
    }

    /// Convenience constructor for a normalized half-space `{ p : n · p <= offset }`.
    #[must_use]
    pub fn half_space(normal: DVec3, offset: f64) -> Self {
        Self::HalfSpace {
            normal: normal.normalize_or(DVec3::Z),
            offset,
        }
    }

    /// Convenience constructor for a finite cylinder along `axis`.
    #[must_use]
    pub fn cylinder(center: DVec3, axis: DVec3, radius: f64, half_length: f64) -> Self {
        Self::Cylinder {
            center,
            axis: axis.normalize_or(DVec3::Z),
            radius: radius.max(0.0),
            half_length: half_length.max(0.0),
        }
    }

    /// Convenience constructor for a hollow cylindrical tube along `axis`.
    #[must_use]
    pub fn tube(
        center: DVec3,
        axis: DVec3,
        inner_radius: f64,
        outer_radius: f64,
        half_length: f64,
    ) -> Self {
        Self::Tube {
            center,
            axis: axis.normalize_or(DVec3::Z),
            inner_radius: inner_radius.max(0.0),
            outer_radius: outer_radius.max(inner_radius.max(0.0)),
            half_length: half_length.max(0.0),
        }
    }

    /// Convenience constructor for a finite capped cone / frustum along `axis`.
    #[must_use]
    pub fn cone(
        center: DVec3,
        axis: DVec3,
        base_radius: f64,
        top_radius: f64,
        half_length: f64,
    ) -> Self {
        Self::Cone {
            center,
            axis: axis.normalize_or(DVec3::Z),
            base_radius: base_radius.max(0.0),
            top_radius: top_radius.max(0.0),
            half_length: half_length.max(0.0),
        }
    }

    /// Boolean union `self ∪ other`.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self::Union(Box::new(self), Box::new(other))
    }

    /// Smooth fillet union `smin(self, other, k)`.
    #[must_use]
    pub fn smooth_union(self, other: Self, k: f64) -> Self {
        Self::SmoothUnion {
            a: Box::new(self),
            b: Box::new(other),
            k: k.max(0.0),
        }
    }

    /// Boolean intersection `self ∩ other`.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        Self::Intersect(Box::new(self), Box::new(other))
    }

    /// Boolean difference `self \ other`.
    #[must_use]
    pub fn difference(self, other: Self) -> Self {
        Self::Difference(Box::new(self), Box::new(other))
    }

    /// Evaluates the exact/conservative signed distance at `p` (`<= 0.0` means inside).
    #[must_use]
    pub fn signed_distance(&self, p: DVec3) -> f64 {
        match self {
            Self::HalfSpace { normal, offset } => normal.dot(p) - *offset,
            Self::Box { min, max } => {
                let center = (*min + *max) * 0.5;
                let half = (*max - *min) * 0.5;
                let q = (p - center).abs() - half;
                q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            }
            Self::Cylinder {
                center,
                axis,
                radius,
                half_length,
            } => {
                let rel = p - *center;
                let h = rel.dot(*axis);
                let radial = (rel - *axis * h).length();
                let d_rad = radial - *radius;
                let d_ax = h.abs() - *half_length;
                let out = DVec3::new(d_rad.max(0.0), d_ax.max(0.0), 0.0).length();
                out + d_rad.max(d_ax).min(0.0)
            }
            Self::Tube {
                center,
                axis,
                inner_radius,
                outer_radius,
                half_length,
            } => {
                let rel = p - *center;
                let h = rel.dot(*axis);
                let radial = (rel - *axis * h).length();
                let d_rad = (radial - *outer_radius).max(*inner_radius - radial);
                let d_ax = h.abs() - *half_length;
                let out = DVec3::new(d_rad.max(0.0), d_ax.max(0.0), 0.0).length();
                out + d_rad.max(d_ax).min(0.0)
            }
            Self::Sphere { center, radius } => (p - *center).length() - *radius,
            Self::Cone {
                center,
                axis,
                base_radius,
                top_radius,
                half_length,
            } => {
                // Exact 2D capped-cone SDF in cylindrical (r, h) coordinates (Inigo Quilez formula).
                let rel = p - *center;
                let h = rel.dot(*axis);
                let qx = (rel - *axis * h).length();
                let qy = h;
                let r1 = *base_radius;
                let r2 = *top_radius;
                let hl = *half_length;
                let k1x = r2;
                let k1y = hl;
                let k2x = r2 - r1;
                let k2y = 2.0 * hl;
                let cax = qx - qx.min(if qy < 0.0 { r1 } else { r2 });
                let cay = qy.abs() - hl;
                let k2_dot = (k2x * k2x + k2y * k2y).max(1e-12);
                let t = (((k1x - qx) * k2x + (k1y - qy) * k2y) / k2_dot).clamp(0.0, 1.0);
                let cbx = qx - k1x + k2x * t;
                let cby = qy - k1y + k2y * t;
                let sign = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                let d2 = (cax * cax + cay * cay).min(cbx * cbx + cby * cby);
                sign * d2.sqrt()
            }
            Self::Union(a, b) => a.signed_distance(p).min(b.signed_distance(p)),
            Self::SmoothUnion { a, b, k } => {
                let da = a.signed_distance(p);
                let db = b.signed_distance(p);
                if *k <= 1e-9 {
                    da.min(db)
                } else {
                    let h = (*k - (da - db).abs()).max(0.0) / *k;
                    da.min(db) - h * h * (*k) * 0.25
                }
            }
            Self::Intersect(a, b) => a.signed_distance(p).max(b.signed_distance(p)),
            Self::Difference(a, b) => a.signed_distance(p).max(-b.signed_distance(p)),
            Self::Transform {
                inner,
                translation,
                rotation,
            } => {
                let local = rotation.inverse() * (p - *translation);
                inner.signed_distance(local)
            }
        }
    }

    /// Returns `true` if `p` lies inside or on the boundary (`sd <= eps`).
    #[must_use]
    pub fn contains(&self, p: DVec3) -> bool {
        self.signed_distance(p) <= 1e-6
    }

    /// Returns `true` if the volume is guaranteed to have finite extent (even if empty).
    #[must_use]
    pub fn is_bounded(&self) -> bool {
        match self {
            Self::HalfSpace { .. } => false,
            Self::Box { .. }
            | Self::Cylinder { .. }
            | Self::Tube { .. }
            | Self::Sphere { .. }
            | Self::Cone { .. } => true,
            Self::Union(a, b) | Self::SmoothUnion { a, b, .. } => a.is_bounded() && b.is_bounded(),
            Self::Intersect(a, b) => a.is_bounded() || b.is_bounded(),
            Self::Difference(a, _) => a.is_bounded(),
            Self::Transform { inner, .. } => inner.is_bounded(),
        }
    }

    /// Returns a conservative finite bounding box, or `None` if the volume is unbounded or empty.
    #[must_use]
    pub fn bounding_box(&self) -> Option<Aabb> {
        match self {
            Self::HalfSpace { .. } => None,
            Self::Box { min, max } => Some(Aabb::new(*min, *max)),
            Self::Cylinder {
                center,
                axis,
                radius,
                half_length,
            } => Some(cylinder_aabb(*center, *axis, *radius, *half_length)),
            Self::Tube {
                center,
                axis,
                outer_radius,
                half_length,
                ..
            } => Some(cylinder_aabb(*center, *axis, *outer_radius, *half_length)),
            Self::Sphere { center, radius } => Some(Aabb::new(
                *center - DVec3::splat(*radius),
                *center + DVec3::splat(*radius),
            )),
            Self::Cone {
                center,
                axis,
                base_radius,
                top_radius,
                half_length,
            } => Some(cylinder_aabb(
                *center,
                *axis,
                base_radius.max(*top_radius),
                *half_length,
            )),
            Self::Union(a, b) => Some(a.bounding_box()?.union(b.bounding_box()?)),
            Self::SmoothUnion { a, b, k } => {
                let u = a.bounding_box()?.union(b.bounding_box()?);
                Some(u.expand((*k * 0.25).max(0.0)))
            }
            Self::Intersect(a, b) => match (a.bounding_box(), b.bounding_box()) {
                (Some(ba), Some(bb)) => ba.intersect(bb),
                (Some(ba), None) => Some(ba),
                (None, Some(bb)) => Some(bb),
                (None, None) => None,
            },
            Self::Difference(a, _) => a.bounding_box(),
            Self::Transform {
                inner,
                translation,
                rotation,
            } => {
                let inner_bb = inner.bounding_box()?;
                let mut min = DVec3::splat(f64::INFINITY);
                let mut max = DVec3::splat(f64::NEG_INFINITY);
                for corner in inner_bb.corners() {
                    let world = *rotation * corner + *translation;
                    min = min.min(world);
                    max = max.max(world);
                }
                Some(Aabb::new(min, max))
            }
        }
    }
}

/// Exact tight AABB of a finite cylinder of radius `r` and half-length `hl` along unit `axis`.
fn cylinder_aabb(center: DVec3, axis: DVec3, r: f64, hl: f64) -> Aabb {
    let a = axis.normalize_or(DVec3::Z);
    let extent = DVec3::new(
        (a.x * hl).abs() + r * (1.0 - a.x * a.x).max(0.0).sqrt(),
        (a.y * hl).abs() + r * (1.0 - a.y * a.y).max(0.0).sqrt(),
        (a.z * hl).abs() + r * (1.0 - a.z * a.z).max(0.0).sqrt(),
    );
    Aabb::new(center - extent, center + extent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_space_is_unbounded_until_intersected() {
        let hs = VolumeExpr::half_space(DVec3::Z, 5.0);
        assert!(hs.bounding_box().is_none());

        let clipped = hs.intersect(VolumeExpr::aabb(DVec3::ZERO, DVec3::splat(10.0)));
        assert!(clipped.bounding_box().is_some());
        assert!(clipped.contains(DVec3::new(5.0, 5.0, 4.0)));
        assert!(!clipped.contains(DVec3::new(5.0, 5.0, 6.0)));
    }

    #[test]
    fn tube_excludes_bore_and_includes_wall() {
        let t = VolumeExpr::tube(DVec3::ZERO, DVec3::Z, 5.0, 10.0, 8.0);
        assert!(!t.contains(DVec3::new(2.0, 0.0, 0.0)));
        assert!(t.contains(DVec3::new(7.5, 0.0, 0.0)));
        assert!(!t.contains(DVec3::new(11.0, 0.0, 0.0)));
    }

    #[test]
    fn cone_tapers_linearly_and_smooth_union_bridges_fillet() {
        let c = VolumeExpr::cone(DVec3::ZERO, DVec3::Z, 6.0, 2.0, 5.0);
        // At z = -4.9 (near base), r=5 is inside; at z = +4.9 (near top), r=5 is outside while r=1.5 is inside.
        assert!(c.contains(DVec3::new(5.0, 0.0, -4.9)));
        assert!(!c.contains(DVec3::new(5.0, 0.0, 4.9)));
        assert!(c.contains(DVec3::new(1.5, 0.0, 4.9)));

        let s1 = VolumeExpr::Sphere {
            center: DVec3::new(-3.0, 0.0, 0.0),
            radius: 2.8,
        };
        let s2 = VolumeExpr::Sphere {
            center: DVec3::new(3.0, 0.0, 0.0),
            radius: 2.8,
        };
        // Sharp union leaves a 0.4 Å gap at the origin; smooth union with k=2.0 bridges it cleanly.
        assert!(!s1.clone().union(s2.clone()).contains(DVec3::ZERO));
        assert!(s1.smooth_union(s2, 2.0).contains(DVec3::ZERO));
    }
}

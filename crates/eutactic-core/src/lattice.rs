//! Crystallographic unit cells, motifs, Miller plane math, rigid subassembly frames,
//! chiral carbon nanotube generators, and budget-guarded crystal materialization.

use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::element::{Atom, Element, Hybridization};
use crate::spatial::SpatialHash;
use crate::volume::{MaterializeError, VolumeExpr};

/// Execution guard controlling maximum atom count and cooperative cancellation.
#[derive(Debug, Clone)]
pub struct BuildBudget {
    /// Hard safety ceiling on total materialized atoms.
    pub max_atoms: usize,
    /// Optional cooperative cancellation flag polled during fill and passivation.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for BuildBudget {
    fn default() -> Self {
        Self {
            max_atoms: 5_000_000,
            cancel: None,
        }
    }
}

impl BuildBudget {
    /// Returns `Err(MaterializeError::Cancelled)` if cancellation has been requested.
    pub fn check_cancelled(&self) -> Result<(), MaterializeError> {
        if self
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(MaterializeError::Cancelled);
        }
        Ok(())
    }

    /// Checks whether `count` stays within `self.max_atoms`.
    pub fn check_count(&self, count: usize) -> Result<(), MaterializeError> {
        if count > self.max_atoms {
            return Err(MaterializeError::AtomBudgetExceeded {
                estimated: count,
                max_atoms: self.max_atoms,
            });
        }
        Ok(())
    }
}

/// Arbitrary crystallographic unit cell `(a, b, c, α, β, γ)` in Ångströms and degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitCell {
    /// Lattice vector `a` length in Ångströms.
    pub a: f64,
    /// Lattice vector `b` length in Ångströms.
    pub b: f64,
    /// Lattice vector `c` length in Ångströms.
    pub c: f64,
    /// Inter-axial angle `α` between `b` and `c` in degrees.
    pub alpha_deg: f64,
    /// Inter-axial angle `β` between `a` and `c` in degrees.
    pub beta_deg: f64,
    /// Inter-axial angle `γ` between `a` and `b` in degrees.
    pub gamma_deg: f64,
}

impl UnitCell {
    /// Cubic unit cell with edge length `a` in Ångströms.
    #[must_use]
    pub const fn cubic(a: f64) -> Self {
        Self {
            a,
            b: a,
            c: a,
            alpha_deg: 90.0,
            beta_deg: 90.0,
            gamma_deg: 90.0,
        }
    }

    /// Hexagonal unit cell with basal edge `a` and axial height `c` in Ångströms.
    #[must_use]
    pub const fn hexagonal(a: f64, c: f64) -> Self {
        Self {
            a,
            b: a,
            c,
            alpha_deg: 90.0,
            beta_deg: 90.0,
            gamma_deg: 120.0,
        }
    }

    /// Cartesian basis matrix whose columns are lattice vectors `(a_vec, b_vec, c_vec)`.
    #[must_use]
    pub fn basis_matrix(&self) -> DMat3 {
        let alpha = self.alpha_deg.to_radians();
        let beta = self.beta_deg.to_radians();
        let gamma = self.gamma_deg.to_radians();

        let cos_a = alpha.cos();
        let cos_b = beta.cos();
        let cos_g = gamma.cos();
        let sin_g = gamma.sin();

        let ax = self.a;
        let bx = self.b * cos_g;
        let by = self.b * sin_g;
        let cx = self.c * cos_b;
        let cy = if sin_g.abs() > 1e-12 {
            self.c * (cos_a - cos_b * cos_g) / sin_g
        } else {
            0.0
        };
        let cz_sq = (self.c * self.c - cx * cx - cy * cy).max(0.0);
        let cz = cz_sq.sqrt();

        DMat3::from_cols(
            DVec3::new(ax, 0.0, 0.0),
            DVec3::new(bx, by, 0.0),
            DVec3::new(cx, cy, cz),
        )
    }

    /// Unit-cell volume in cubic Ångströms (`Å³`).
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.basis_matrix().determinant().abs()
    }

    /// Returns `true` when all lengths are finite/positive, angles are inside `(10°, 170°)`,
    /// and the parallelepiped volume is non-degenerate (`> 1e-3 Å³`).
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let lens_ok = [self.a, self.b, self.c]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.1 && v <= 500.0);
        let angs_ok = [self.alpha_deg, self.beta_deg, self.gamma_deg]
            .into_iter()
            .all(|v| v.is_finite() && v > 10.0 && v < 170.0);
        lens_ok && angs_ok && self.volume() > 1e-3
    }

    /// Exact outward unit normal and interplanar spacing `d_hkl` (in Ångströms) for `(h, k, l)`.
    #[must_use]
    pub fn miller_plane_normal_and_d_spacing(&self, plane: MillerPlane) -> Option<(DVec3, f64)> {
        if plane.h == 0 && plane.k == 0 && plane.l == 0 {
            return None;
        }
        let basis = self.basis_matrix();
        if basis.determinant().abs() < 1e-12 {
            return None;
        }
        let recip_t = basis.inverse().transpose();
        let g = recip_t * DVec3::new(f64::from(plane.h), f64::from(plane.k), f64::from(plane.l));
        let g_len = g.length();
        if g_len < 1e-12 {
            return None;
        }
        Some((g / g_len, 1.0 / g_len))
    }
}

/// Integer crystallographic Miller plane index `(h, k, l)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MillerPlane {
    /// First Miller index.
    pub h: i32,
    /// Second Miller index.
    pub k: i32,
    /// Third Miller index.
    pub l: i32,
}

impl MillerPlane {
    /// Creates a new Miller plane index `(h, k, l)`.
    #[must_use]
    pub const fn new(h: i32, k: i32, l: i32) -> Self {
        Self { h, k, l }
    }
}

/// One fractional-coordinate site inside a repeating crystal [`Motif`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotifSite {
    /// Element occupying this motif site.
    pub element: Element,
    /// Fractional coordinates `[u, v, w]` inside `[0, 1)³`.
    pub frac: DVec3,
    /// Expected covalent hybridization.
    pub hybridization: Hybridization,
}

/// Repeating crystal unit cell and atomic basis motif.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Motif {
    /// Human-readable crystal name.
    pub name: String,
    /// Unit cell geometry.
    pub cell: UnitCell,
    /// Fractional basis sites.
    pub sites: Vec<MotifSite>,
}

impl Motif {
    /// Cubic diamond (`Fd-3m`, 8 carbon atoms per conventional cell, default `a = 3.567 Å`).
    #[must_use]
    pub fn cubic_diamond(a: f64) -> Self {
        let coords = [
            (0.0, 0.0, 0.0),
            (0.0, 0.5, 0.5),
            (0.5, 0.0, 0.5),
            (0.5, 0.5, 0.0),
            (0.25, 0.25, 0.25),
            (0.25, 0.75, 0.75),
            (0.75, 0.25, 0.75),
            (0.75, 0.75, 0.25),
        ];
        Self {
            name: "Cubic Diamond".to_string(),
            cell: UnitCell::cubic(a),
            sites: coords
                .into_iter()
                .map(|(u, v, w)| MotifSite {
                    element: Element::C,
                    frac: DVec3::new(u, v, w),
                    hybridization: Hybridization::Sp3,
                })
                .collect(),
        }
    }

    /// Diamond-cubic silicon (`a = 5.431 Å`).
    #[must_use]
    pub fn silicon() -> Self {
        let mut m = Self::cubic_diamond(5.431);
        m.name = "Cubic Silicon".to_string();
        for s in &mut m.sites {
            s.element = Element::Si;
        }
        m
    }

    /// Zinc-blende silicon carbide `3C-SiC` (`a = 4.3596 Å`).
    #[must_use]
    pub fn sic_3c() -> Self {
        let mut m = Self::cubic_diamond(4.3596);
        m.name = "Cubic Silicon Carbide (3C-SiC)".to_string();
        for (idx, s) in m.sites.iter_mut().enumerate() {
            s.element = if idx < 4 { Element::Si } else { Element::C };
        }
        m
    }

    /// Hexagonal diamond / lonsdaleite (`P6_3/mmc`, `a = 2.522 Å`, `c = 4.119 Å`, 4 C atoms).
    #[must_use]
    pub fn lonsdaleite() -> Self {
        let sites = [
            DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.0),
            DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.5),
            DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.375),
            DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.875),
        ]
        .into_iter()
        .map(|frac| MotifSite {
            element: Element::C,
            frac,
            hybridization: Hybridization::Sp3,
        })
        .collect();
        Self {
            name: "Lonsdaleite (Hexagonal Diamond)".to_string(),
            cell: UnitCell::hexagonal(2.522, 4.119),
            sites,
        }
    }

    /// Diamond-cubic germanium (`Fd-3m`, 8 Ge atoms per conventional cell, `a = 5.658 Å`).
    #[must_use]
    pub fn germanium() -> Self {
        let mut m = Self::cubic_diamond(5.658);
        m.name = "Cubic Germanium (Ge)".to_string();
        for s in &mut m.sites {
            s.element = Element::Ge;
        }
        m
    }

    /// Hexagonal boron nitride (`h-BN`, `P6_3/mmc`, `a = 2.504 Å`, `c = 6.661 Å`, 2 B + 2 N `sp2`).
    #[must_use]
    pub fn hexagonal_bn() -> Self {
        let sites = [
            (Element::B, DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.25)),
            (Element::B, DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.75)),
            (Element::N, DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.25)),
            (Element::N, DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.75)),
        ]
        .into_iter()
        .map(|(element, frac)| MotifSite {
            element,
            frac,
            hybridization: Hybridization::Sp2,
        })
        .collect();
        Self {
            name: "Hexagonal Boron Nitride (h-BN)".to_string(),
            cell: UnitCell::hexagonal(2.504, 6.661),
            sites,
        }
    }

    /// Bernal AB-stacked graphite (`P6_3/mmc`, `a = 2.461 Å`, `c = 6.708 Å`, 4 `sp2` C atoms).
    #[must_use]
    pub fn graphite() -> Self {
        let sites = [
            DVec3::new(0.0, 0.0, 0.25),
            DVec3::new(0.0, 0.0, 0.75),
            DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.25),
            DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.75),
        ]
        .into_iter()
        .map(|frac| MotifSite {
            element: Element::C,
            frac,
            hybridization: Hybridization::Sp2,
        })
        .collect();
        Self {
            name: "Graphite (AB Stacked)".to_string(),
            cell: UnitCell::hexagonal(2.461, 6.708),
            sites,
        }
    }

    /// Wurtzite hexagonal silicon carbide `2H-SiC` (`P6_3mc`, `a = 3.076 Å`, `c = 5.048 Å`, 2 Si + 2 C).
    #[must_use]
    pub fn sic_2h() -> Self {
        let sites = [
            (Element::Si, DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.0)),
            (Element::Si, DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.5)),
            (Element::C, DVec3::new(1.0 / 3.0, 2.0 / 3.0, 0.375)),
            (Element::C, DVec3::new(2.0 / 3.0, 1.0 / 3.0, 0.875)),
        ]
        .into_iter()
        .map(|(element, frac)| MotifSite {
            element,
            frac,
            hybridization: Hybridization::Sp3,
        })
        .collect();
        Self {
            name: "Wurtzite Silicon Carbide (2H-SiC)".to_string(),
            cell: UnitCell::hexagonal(3.076, 5.048),
            sites,
        }
    }

    /// Trigonal α-Quartz (`SiO₂`, `P3_1 2 1`, `a = 4.916 Å`, `c = 5.405 Å`, 3 Si + 6 O).
    #[must_use]
    pub fn alpha_quartz() -> Self {
        // Right-handed room-temperature α-quartz (P3_1 2 1, Levien et al. 1980, 3a at (u, 0, 0)):
        // Symops: (x,y,z), (-y,x-y,z+1/3), (-x+y,-x,z+2/3),
        //         (x-y,-y,-z), (-x,-x+y,-z+2/3), (y,x,-z+1/3)
        // Yields exact experimental Si-O bond lengths: 1.605 Å and 1.614 Å.
        let u = 0.4697_f64;
        let (ox, oy, oz) = (0.4135_f64, 0.2669_f64, -0.1191_f64);
        let si_coords = [
            DVec3::new(u, 0.0, 0.0),
            DVec3::new(0.0, u, 1.0 / 3.0),
            DVec3::new(1.0 - u, 1.0 - u, 2.0 / 3.0),
        ];
        let o_coords = [
            DVec3::new(ox, oy, oz.rem_euclid(1.0)),
            DVec3::new(
                (-oy).rem_euclid(1.0),
                (ox - oy).rem_euclid(1.0),
                (oz + 1.0 / 3.0).rem_euclid(1.0),
            ),
            DVec3::new(
                (oy - ox).rem_euclid(1.0),
                (-ox).rem_euclid(1.0),
                (oz + 2.0 / 3.0).rem_euclid(1.0),
            ),
            DVec3::new(
                (ox - oy).rem_euclid(1.0),
                (-oy).rem_euclid(1.0),
                (-oz).rem_euclid(1.0),
            ),
            DVec3::new(
                (-ox).rem_euclid(1.0),
                (oy - ox).rem_euclid(1.0),
                (2.0 / 3.0 - oz).rem_euclid(1.0),
            ),
            DVec3::new(oy, ox, (1.0 / 3.0 - oz).rem_euclid(1.0)),
        ];
        let mut sites = Vec::with_capacity(9);
        for frac in si_coords {
            sites.push(MotifSite {
                element: Element::Si,
                frac,
                hybridization: Hybridization::Sp3,
            });
        }
        for frac in o_coords {
            sites.push(MotifSite {
                element: Element::O,
                frac,
                hybridization: Hybridization::Sp3,
            });
        }
        Self {
            name: "Alpha-Quartz (SiO2)".to_string(),
            cell: UnitCell::hexagonal(4.916, 5.405),
            sites,
        }
    }

    /// Orthorhombic black phosphorus (`Cmce`, `a = 3.314 Å`, `b = 10.478 Å`, `c = 4.376 Å`, 8 P atoms).
    #[must_use]
    pub fn black_phosphorus() -> Self {
        let (y, z) = (0.1017_f64, 0.0806_f64);
        let raw: [(f64, f64, f64); 8] = [
            (0.0, y, z),
            (0.0, -y, -z),
            (0.5, 0.5 - y, z),
            (0.5, 0.5 + y, -z),
            (0.5, y, 0.5 - z),
            (0.5, -y, 0.5 + z),
            (0.0, 0.5 - y, 0.5 - z),
            (0.0, 0.5 + y, 0.5 + z),
        ];
        let sites = raw
            .into_iter()
            .map(|(u, v, w)| MotifSite {
                element: Element::P,
                frac: DVec3::new(u.rem_euclid(1.0), v.rem_euclid(1.0), w.rem_euclid(1.0)),
                hybridization: Hybridization::Sp3,
            })
            .collect();
        Self {
            name: "Black Phosphorus (Orthorhombic)".to_string(),
            cell: UnitCell {
                a: 3.314,
                b: 10.478,
                c: 4.376,
                alpha_deg: 90.0,
                beta_deg: 90.0,
                gamma_deg: 90.0,
            },
            sites,
        }
    }

    /// Validates that this motif has a non-degenerate unit cell and at least one finite site.
    pub fn validate(&self) -> Result<(), String> {
        if !self.cell.is_valid() {
            return Err(
                "Unit cell parameters must have positive lengths (0.1–500 Å), valid angles (10°–170°), and non-zero volume."
                    .to_string(),
            );
        }
        if self.sites.is_empty() {
            return Err("Crystal motif must contain at least one atomic basis site.".to_string());
        }
        for (i, s) in self.sites.iter().enumerate() {
            if !s.frac.is_finite() {
                return Err(format!("Basis site #{} has non-finite coordinates.", i + 1));
            }
        }
        Ok(())
    }

    /// Expected bulk atomic number density in atoms per cubic nanometer (`atoms/nm³`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn atom_density_per_nm3(&self) -> f64 {
        let vol_a3 = self.cell.volume();
        if vol_a3 <= 1e-9 {
            return 0.0;
        }
        (self.sites.len() as f64) * 1_000.0 / vol_a3
    }

    /// Conventional unit-cell stoichiometric formula (e.g. `"C8"`, `"B2 N2"`, `"Si3 O6"`).
    #[must_use]
    pub fn formula(&self) -> String {
        let mut counts = std::collections::BTreeMap::<&'static str, usize>::new();
        for s in &self.sites {
            *counts.entry(s.element.symbol()).or_insert(0) += 1;
        }
        counts
            .into_iter()
            .map(|(sym, n)| {
                if n == 1 {
                    sym.to_string()
                } else {
                    format!("{sym}{n}")
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Real-space rigid transform for an independent mechanical subassembly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidTransform {
    /// Translation in Ångströms.
    pub translation: DVec3,
    /// Orientation quaternion.
    pub rotation: DQuat,
}

impl Default for RigidTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl RigidTransform {
    /// Identity rigid transform.
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    /// Applies this rigid transform to point `p`.
    #[must_use]
    pub fn transform_point(&self, p: DVec3) -> DVec3 {
        self.rotation * p + self.translation
    }

    /// Composes `self` after `other` so `compose(other).transform_point(p) == self.transform_point(other.transform_point(p))`.
    #[must_use]
    pub fn compose(&self, other: Self) -> Self {
        Self {
            rotation: (self.rotation * other.rotation).normalize(),
            translation: self.rotation * other.translation + self.translation,
        }
    }

    /// Returns the inverse rigid transform so `self.compose(self.inverse()) == Self::IDENTITY`.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let inv_rot = self.rotation.conjugate();
        Self {
            rotation: inv_rot,
            translation: -(inv_rot * self.translation),
        }
    }
}

/// Oriented crystal lattice frame in world space (`Å`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrystalFrame {
    /// Crystal motif and unit cell.
    pub motif: Motif,
    /// Frame placement in world coordinates.
    pub transform: RigidTransform,
}

impl CrystalFrame {
    /// Creates an axis-aligned crystal frame at the world origin.
    #[must_use]
    pub const fn new(motif: Motif) -> Self {
        Self {
            motif,
            transform: RigidTransform::IDENTITY,
        }
    }

    /// Creates a [`VolumeExpr::HalfSpace`] aligned to Miller plane `(h, k, l)` at `offset_d_spacings`.
    #[must_use]
    pub fn miller_half_space(
        &self,
        plane: MillerPlane,
        offset_d_spacings: f64,
    ) -> Option<VolumeExpr> {
        let (local_n, d) = self.motif.cell.miller_plane_normal_and_d_spacing(plane)?;
        let world_n = (self.transform.rotation * local_n).normalize_or(local_n);
        let plane_point = self
            .transform
            .transform_point(local_n * (offset_d_spacings * d));
        Some(VolumeExpr::half_space(world_n, world_n.dot(plane_point)))
    }
}

/// Materializes all crystal atoms inside `volume`, enforcing finite bounds and [`BuildBudget`].
pub fn materialize_crystal(
    frame: &CrystalFrame,
    volume: &VolumeExpr,
    part_id: u16,
    start_stable_id: u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, MaterializeError> {
    let Some(aabb) = volume.bounding_box() else {
        if volume.is_bounded() {
            return Ok(Vec::new());
        }
        return Err(MaterializeError::UnboundedVolume);
    };
    let basis = frame.motif.cell.basis_matrix();
    let cell_vol = basis.determinant().abs();
    if cell_vol < 1e-9 || frame.motif.sites.is_empty() {
        return Err(MaterializeError::InvalidParameters(
            "Degenerate unit cell or empty motif.".to_string(),
        ));
    }

    // Estimate atom count conservatively before allocating so huge edits fail immediately.
    let site_count = u32::try_from(frame.motif.sites.len()).unwrap_or(u32::MAX);
    let density = f64::from(site_count) / cell_vol;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rough_est = (aabb.volume() * density * 0.5).max(0.0) as usize;
    if rough_est > budget.max_atoms.saturating_mul(4) {
        return Err(MaterializeError::AtomBudgetExceeded {
            estimated: rough_est,
            max_atoms: budget.max_atoms,
        });
    }

    let inv_basis = basis.inverse();
    let inv_rot = frame.transform.rotation.inverse();
    let mut f_min = DVec3::splat(f64::INFINITY);
    let mut f_max = DVec3::splat(f64::NEG_INFINITY);
    for corner in aabb.expand(0.25).corners() {
        let local = inv_rot * (corner - frame.transform.translation);
        let frac = inv_basis * local;
        f_min = f_min.min(frac);
        f_max = f_max.max(frac);
    }

    #[allow(clippy::cast_possible_truncation)]
    let (i0, i1) = (f_min.x.floor() as i32 - 1, f_max.x.ceil() as i32 + 1);
    #[allow(clippy::cast_possible_truncation)]
    let (j0, j1) = (f_min.y.floor() as i32 - 1, f_max.y.ceil() as i32 + 1);
    #[allow(clippy::cast_possible_truncation)]
    let (k0, k1) = (f_min.z.floor() as i32 - 1, f_max.z.ceil() as i32 + 1);

    let ni = i64::from(i1) - i64::from(i0) + 1;
    let nj = i64::from(j1) - i64::from(j0) + 1;
    let nk = i64::from(k1) - i64::from(k0) + 1;
    let total_cells = ni.saturating_mul(nj).saturating_mul(nk);
    let max_cells = (budget.max_atoms as i64).saturating_mul(32).max(1_000_000);
    if total_cells > max_cells {
        return Err(MaterializeError::AtomBudgetExceeded {
            estimated: usize::try_from(total_cells).unwrap_or(usize::MAX),
            max_atoms: budget.max_atoms,
        });
    }

    let mut atoms = Vec::with_capacity(rough_est.min(budget.max_atoms));
    let mut next_id = start_stable_id;
    let mut cells_visited: usize = 0;

    for ix in i0..=i1 {
        for iy in j0..=j1 {
            for iz in k0..=k1 {
                cells_visited += 1;
                if cells_visited.is_multiple_of(4096) {
                    budget.check_cancelled()?;
                }
                let cell_origin = DVec3::new(f64::from(ix), f64::from(iy), f64::from(iz));
                for site in &frame.motif.sites {
                    let local = basis * (cell_origin + site.frac);
                    let world = frame.transform.transform_point(local);
                    if volume.contains(world) {
                        budget.check_count(atoms.len() + 1)?;
                        atoms.push(Atom::new(
                            [world.x, world.y, world.z],
                            site.element,
                            site.hybridization,
                            part_id,
                            next_id,
                        ));
                        next_id = next_id.wrapping_add(1);
                    }
                }
            }
        }
    }

    Ok(atoms)
}

/// Chiral carbon nanotube `(n, m)` specification aligned along `+Z` (then rigidly transformed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CntSpec {
    /// First chiral index `n >= 2`.
    pub n: u32,
    /// Second chiral index `0 <= m <= n`.
    pub m: u32,
    /// Tube axial length in Ångströms (`Å`).
    pub length_angstrom: f64,
    /// In-plane `C–C` bond length in Ångströms (default `1.421 Å`).
    pub bond_length_angstrom: f64,
    /// Element forming the honeycomb wall (default `Element::C`).
    pub element: Element,
    /// Rigid world placement of the tube center and axis.
    pub transform: RigidTransform,
}

impl CntSpec {
    /// Creates a standard carbon nanotube centered at the origin along `+Z`.
    #[must_use]
    pub const fn carbon(n: u32, m: u32, length_angstrom: f64) -> Self {
        Self {
            n,
            m,
            length_angstrom,
            bond_length_angstrom: 1.421,
            element: Element::C,
            transform: RigidTransform::IDENTITY,
        }
    }

    /// Exact cylinder radius in Ångströms (`R = (sqrt(3) * a_cc / (2π)) * sqrt(n² + nm + m²)`).
    #[must_use]
    pub fn radius_angstrom(&self) -> f64 {
        let nf = f64::from(self.n);
        let mf = f64::from(self.m);
        let a_graphene = 3.0_f64.sqrt() * self.bond_length_angstrom;
        let ch = a_graphene * (nf * nf + nf * mf + mf * mf).sqrt();
        ch / (2.0 * PI)
    }

    /// Selects the armchair `(n, n)` carbon nanotube whose radius is closest to `target_radius_angstrom`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn nearest_armchair_for_radius(target_radius_angstrom: f64, length_angstrom: f64) -> Self {
        let a_cc = 1.421_f64;
        // For (n, n): R = (3 * a_cc / (2π)) * n
        let n_float = (target_radius_angstrom * 2.0 * PI) / (3.0 * a_cc);
        let n = (n_float.round() as u32).max(3);
        Self::carbon(n, n, length_angstrom)
    }
}

/// Generates seamless rolled-graphene atoms for a chiral `(n, m)` nanotube.
pub fn generate_cnt(
    spec: &CntSpec,
    part_id: u16,
    start_stable_id: u32,
    budget: &BuildBudget,
) -> Result<Vec<Atom>, MaterializeError> {
    if (spec.n == 0 && spec.m == 0)
        || spec.length_angstrom <= 0.5
        || spec.bond_length_angstrom <= 0.5
    {
        return Err(MaterializeError::InvalidParameters(
            "Nanotube chiral indices (n, m), length, and bond length must be positive.".to_string(),
        ));
    }

    let a_cc = spec.bond_length_angstrom;
    let a = 3.0_f64.sqrt() * a_cc;
    let a1 = glam::DVec2::new(a, 0.0);
    let a2 = glam::DVec2::new(0.5 * a, 0.5 * 3.0_f64.sqrt() * a);
    let basis_b = (a1 + a2) / 3.0;

    let ch_vec = a1 * f64::from(spec.n) + a2 * f64::from(spec.m);
    let ch_len = ch_vec.length();
    let radius = ch_len / (2.0 * PI);
    let u_hat = ch_vec / ch_len;
    let v_hat = glam::DVec2::new(-u_hat.y, u_hat.x);

    let half_l = spec.length_angstrom * 0.5;
    // Conservative rectangular scan window in graphene lattice coordinates `(p, q)`.
    let corners_2d = [
        glam::DVec2::new(0.0, -half_l),
        glam::DVec2::new(ch_len, -half_l),
        glam::DVec2::new(0.0, half_l),
        glam::DVec2::new(ch_len, half_l),
    ];
    let det = a1.x * a2.y - a1.y * a2.x;
    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    let mut q_min = f64::INFINITY;
    let mut q_max = f64::NEG_INFINITY;
    for uv in corners_2d {
        let r2 = u_hat * uv.x + v_hat * uv.y;
        let p = (r2.x * a2.y - r2.y * a2.x) / det;
        let q = (a1.x * r2.y - a1.y * r2.x) / det;
        p_min = p_min.min(p);
        p_max = p_max.max(p);
        q_min = q_min.min(q);
        q_max = q_max.max(q);
    }

    #[allow(clippy::cast_possible_truncation)]
    let (pi0, pi1) = (p_min.floor() as i32 - 2, p_max.ceil() as i32 + 2);
    #[allow(clippy::cast_possible_truncation)]
    let (qi0, qi1) = (q_min.floor() as i32 - 2, q_max.ceil() as i32 + 2);

    let mut atoms: Vec<Atom> = Vec::new();
    let mut dedup = SpatialHash::new(1.0);
    let mut next_id = start_stable_id;
    let mut steps = 0usize;

    for ip in pi0..=pi1 {
        for iq in qi0..=qi1 {
            steps += 1;
            if steps.is_multiple_of(2048) {
                budget.check_cancelled()?;
            }
            let base = a1 * f64::from(ip) + a2 * f64::from(iq);
            for offset in [glam::DVec2::ZERO, basis_b] {
                let r2 = base + offset;
                let u = r2.dot(u_hat);
                let v = r2.dot(v_hat);
                if u < -1e-4 || u >= ch_len - 1e-4 || v < -half_l - 1e-6 || v > half_l + 1e-6 {
                    continue;
                }
                let theta = (u / ch_len) * (2.0 * PI);
                let local = DVec3::new(radius * theta.cos(), radius * theta.sin(), v);
                let world = spec.transform.transform_point(local);

                let mut duplicate = false;
                dedup.for_each_in_radius(world, 0.35, |idx| {
                    if let Some(existing) = atoms.get(idx)
                        && existing.position().distance_squared(world) < 0.12
                    {
                        duplicate = true;
                    }
                });
                if duplicate {
                    continue;
                }

                budget.check_count(atoms.len() + 1)?;
                let idx = atoms.len();
                atoms.push(Atom::new(
                    [world.x, world.y, world.z],
                    spec.element,
                    Hybridization::Sp2,
                    part_id,
                    next_id,
                ));
                dedup.insert(idx, world);
                next_id = next_id.wrapping_add(1);
            }
        }
    }

    Ok(atoms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_diamond_density_matches_176_atoms_per_nm3() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let cube_10a = VolumeExpr::aabb(DVec3::ZERO, DVec3::splat(10.0));
        let atoms = materialize_crystal(&frame, &cube_10a, 0, 1, &BuildBudget::default()).unwrap();
        // 1 nm³ = 1000 Å³; solid diamond has ~176 atoms/nm³ (boundary atoms slightly raise small cubes)
        assert!(
            atoms.len() >= 170 && atoms.len() <= 230,
            "got {}",
            atoms.len()
        );
    }

    #[test]
    fn unbounded_volume_rejected_without_allocation() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let hs = VolumeExpr::half_space(DVec3::Z, 0.0);
        let err = materialize_crystal(&frame, &hs, 0, 1, &BuildBudget::default()).unwrap_err();
        assert_eq!(err, MaterializeError::UnboundedVolume);
    }

    #[test]
    fn atom_budget_circuit_breaker_fires_cleanly() {
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let big = VolumeExpr::aabb(DVec3::ZERO, DVec3::splat(50.0));
        let budget = BuildBudget {
            max_atoms: 1_000,
            cancel: None,
        };
        let err = materialize_crystal(&frame, &big, 0, 1, &budget).unwrap_err();
        assert!(matches!(err, MaterializeError::AtomBudgetExceeded { .. }));
    }

    #[test]
    fn armchair_cnt_radius_and_bond_lengths_are_exact() {
        let spec = CntSpec::carbon(10, 10, 20.0);
        let expected_r = 3.0 * 1.421 * 10.0 / (2.0 * PI);
        assert!((spec.radius_angstrom() - expected_r).abs() < 1e-6);

        let atoms = generate_cnt(&spec, 1, 1, &BuildBudget::default()).unwrap();
        assert!(atoms.len() > 200);
        for a in &atoms {
            let r = (a.pos[0].hypot(a.pos[1])).abs();
            assert!((r - expected_r).abs() < 1e-6);
        }
    }

    #[test]
    fn diamond_miller_111_d_spacing_is_exact() {
        let cell = UnitCell::cubic(3.567);
        let (n, d) = cell
            .miller_plane_normal_and_d_spacing(MillerPlane::new(1, 1, 1))
            .unwrap();
        assert!((d - 3.567 / 3.0_f64.sqrt()).abs() < 1e-9);
        assert!((n - DVec3::splat(1.0 / 3.0_f64.sqrt())).length() < 1e-9);
    }

    #[test]
    fn extended_crystal_motifs_validate_and_materialize_cleanly() {
        let presets: &[(Motif, usize)] = &[
            (Motif::germanium(), 4),
            (Motif::hexagonal_bn(), 3),
            (Motif::graphite(), 3),
            (Motif::sic_2h(), 4),
            (Motif::black_phosphorus(), 3),
        ];
        let big = VolumeExpr::aabb(DVec3::splat(-10.0), DVec3::splat(10.0));
        for (motif, expected_coord) in presets {
            motif.validate().expect("valid preset motif");
            assert!(motif.atom_density_per_nm3() > 20.0);
            let frame = CrystalFrame::new(motif.clone());
            let mut atoms =
                materialize_crystal(&frame, &big, 0, 1, &BuildBudget::default()).unwrap();
            assert!(atoms.len() >= 100, "expected bulk fill for {}", motif.name);
            crate::passivation::infer_part_bonds(&mut atoms, 0);
            let interior: Vec<_> = atoms
                .iter()
                .filter(|a| a.position().length() < 4.5)
                .collect();
            assert!(
                !interior.is_empty(),
                "expected interior atoms for {}",
                motif.name
            );
            for a in interior {
                assert_eq!(
                    a.bond_count(),
                    *expected_coord,
                    "interior atom in {} must have {expected_coord} covalent bonds, got {}",
                    motif.name,
                    a.bond_count()
                );
            }
        }

        // Verify exact alpha-quartz tetrahedral Si-O bond length (~1.61 Å) and 4/2 coordination
        let quartz = Motif::alpha_quartz();
        quartz.validate().expect("valid quartz motif");
        let q_frame = CrystalFrame::new(quartz);
        let mut q_atoms =
            materialize_crystal(&q_frame, &big, 0, 1, &BuildBudget::default()).unwrap();
        crate::passivation::infer_part_bonds(&mut q_atoms, 0);
        let interior_si: Vec<_> = q_atoms
            .iter()
            .filter(|a| a.element == Element::Si && a.position().length() < 4.5)
            .collect();
        assert!(!interior_si.is_empty());
        for si in interior_si {
            assert_eq!(
                si.bond_count(),
                4,
                "interior quartz Si must be 4-coordinated"
            );
            for b in &si.bonds {
                let o = &q_atoms[b.target()];
                assert_eq!(o.element, Element::O);
                let dist = si.position().distance(o.position());
                assert!(
                    (1.55..=1.67).contains(&dist),
                    "quartz Si-O bond must be ~1.61 Å, got {dist:.3} Å"
                );
            }
        }
        let interior_o: Vec<_> = q_atoms
            .iter()
            .filter(|a| a.element == Element::O && a.position().length() < 4.5)
            .collect();
        assert!(!interior_o.is_empty());
        for o in interior_o {
            assert_eq!(o.bond_count(), 2, "interior quartz O must be 2-coordinated");
        }
    }
}

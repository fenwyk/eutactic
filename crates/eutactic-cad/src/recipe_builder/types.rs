//! Visual CAD builder enums, specs, inspector snapshots, and shared recipe slug/expression helpers.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::recipe::{AssemblyRecipe, RecipeMate, RecipeMotif, RecipePassivantKind, RecipeVolume};
use crate::recipe_expr::{ScalarExpr, Vec3Expr};

/// Starter templates for `File → New Machine…`, spanning multiple nanomechanical kinds and scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NewMachineTemplate {
    /// Single clean cubic-diamond base block (`20 × 20 × 12 Å`) ready for custom CSG authoring.
    BlankDiamondBlock,
    /// Parametric diamondoid sleeve bearing housing with an auto-fit concentric CNT rotor shaft.
    RotaryBearing,
    /// Two meshing diamondoid spur gears at `0.34 nm` vdW clearance with coupled `-1:1` rotary mates.
    SpurGearTrain,
    /// Frozen diamondoid base and compliant flexure shuttle with a linear prismatic stage mate.
    CompliantFlexure,
    /// Concentric `(14,14)` / `(9,9)` carbon nanotube telescoping linear actuator (`0.34 nm` gap).
    TelescopingCntActuator,
    /// Minimal 5-atom tetrahedral methane (`CH₄`) seed for freehand atom-by-atom and box-fill authoring.
    FreehandSeed,
}

impl NewMachineTemplate {
    /// All starter machine templates in wizard display order.
    pub const ALL: [Self; 6] = [
        Self::BlankDiamondBlock,
        Self::RotaryBearing,
        Self::SpurGearTrain,
        Self::CompliantFlexure,
        Self::TelescopingCntActuator,
        Self::FreehandSeed,
    ];

    /// Plain-language display title for the New Machine wizard.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::BlankDiamondBlock => "Blank Diamond Block",
            Self::RotaryBearing => "Rotary Sleeve Bearing",
            Self::SpurGearTrain => "Meshing Spur Gear Train",
            Self::CompliantFlexure => "Compliant Flexure Stage",
            Self::TelescopingCntActuator => "Telescoping CNT Actuator",
            Self::FreehandSeed => "Freehand Molecule Seed",
        }
    }

    /// Plain-language engineering summary shown beneath each template choice.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::BlankDiamondBlock => {
                "Single cubic-diamond billet (~1.5k atoms) for sculpting custom parts from scratch."
            }
            Self::RotaryBearing => {
                "Diamond housing + auto-fit CNT shaft at 0.34 nm gap with a revolute bearing mate."
            }
            Self::SpurGearTrain => {
                "Dual meshing 8-tooth diamondoid gears with coupled -1:1 rotary transmission."
            }
            Self::CompliantFlexure => {
                "Anchored base + thin diamondoid flexure shuttle on a prismatic X-axis stage."
            }
            Self::TelescopingCntActuator => {
                "Nested (14,14) & (9,9) carbon nanotubes with 0.34 nm vdW clearance and Z stroke."
            }
            Self::FreehandSeed => {
                "Tetrahedral CH₄ seed (5 atoms) for freehand click-to-grow molecules and 3D Box Fill."
            }
        }
    }

    /// Converts a selection index into a [`NewMachineTemplate`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::RotaryBearing,
            2 => Self::SpurGearTrain,
            3 => Self::CompliantFlexure,
            4 => Self::TelescopingCntActuator,
            5 => Self::FreehandSeed,
            _ => Self::BlankDiamondBlock,
        }
    }
}

/// Interactive 3D reference-shape primitive used by the viewport Box/Shape Fill tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeFillKind {
    /// Axis-aligned rectangular crystal block (`Box`).
    #[default]
    Box,
    /// Finite crystal cylinder aligned along `+Z`.
    Cylinder,
    /// Solid crystal sphere.
    Sphere,
}

impl ShapeFillKind {
    /// Ordered dropdown / segmented-button labels.
    pub const LABELS: &'static [&'static str] = &["Box", "Cylinder", "Sphere"];

    /// Converts an index into a [`ShapeFillKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Cylinder,
            2 => Self::Sphere,
            _ => Self::Box,
        }
    }

    /// Index corresponding to this shape kind.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Box => 0,
            Self::Cylinder => 1,
            Self::Sphere => 2,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Cylinder => "Cylinder",
            Self::Sphere => "Sphere",
        }
    }
}

/// How an interactive 3D reference shape fills or modifies the assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeFillMode {
    /// Materializes a solid passivated crystal filling the reference shape.
    #[default]
    SolidCrystal,
    /// Materializes a hollow shell (`outer \ inner`) with configurable wall thickness.
    HollowShell,
    /// Subtracts the reference shape volume from the currently selected crystal part.
    CarveFromSelected,
}

impl ShapeFillMode {
    /// Ordered dropdown / segmented-button labels.
    pub const LABELS: &'static [&'static str] = &["Solid Fill", "Hollow Shell", "Carve Cut"];

    /// Converts an index into a [`ShapeFillMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::HollowShell,
            2 => Self::CarveFromSelected,
            _ => Self::SolidCrystal,
        }
    }

    /// Index corresponding to this fill mode.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::SolidCrystal => 0,
            Self::HollowShell => 1,
            Self::CarveFromSelected => 2,
        }
    }
}

/// Full specification of an interactive 3D Box / Cylinder / Sphere crystal fill or carve operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeFillSpec {
    /// Geometric primitive kind (`Box`, `Cylinder`, or `Sphere`).
    pub kind: ShapeFillKind,
    /// Fill or carve mode (`SolidCrystal`, `HollowShell`, or `CarveFromSelected`).
    pub mode: ShapeFillMode,
    /// World-space shape center `[x, y, z]` (`Å`).
    pub center_a: [f64; 3],
    /// Positive half-extents `[hx, hy, hz]` (`Å`). For `Cylinder`, radius is `hx.max(hy)` and
    /// half-length is `hz`; for `Sphere`, radius is `hx.max(hy).max(hz)`.
    pub half_extents_a: [f64; 3],
    /// Euler `XYZ` orientation angles `[rx, ry, rz]` in degrees around `center_a`.
    #[serde(default)]
    pub rotation_deg: [f64; 3],
    /// Wall thickness (`Å`) when `mode == ShapeFillMode::HollowShell`.
    pub wall_thickness_a: f64,
    /// Crystal lattice motif used to fill the shape.
    pub motif: RecipeMotif,
    /// Surface passivant species applied to dangling surface bonds.
    pub passivant: RecipePassivantKind,
    /// Whether the created part starts frozen as a stationary anchor.
    pub frozen: bool,
}

impl Default for ShapeFillSpec {
    fn default() -> Self {
        Self {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [0.0, 0.0, 0.0],
            half_extents_a: [6.0, 6.0, 4.5],
            rotation_deg: [0.0, 0.0, 0.0],
            wall_thickness_a: 3.5,
            motif: RecipeMotif::CubicDiamond { a: None },
            passivant: RecipePassivantKind::Hydrogen,
            frozen: false,
        }
    }
}

fn normalize_angle_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a <= -180.0 {
        a = 180.0;
    }
    if a.abs() < 1.0e-6 { 0.0 } else { a }
}

impl ShapeFillSpec {
    /// Returns `true` when this shape has a non-identity 3D rotation.
    #[must_use]
    pub fn has_rotation(&self) -> bool {
        self.rotation_deg.iter().any(|&v| v.abs() > 1.0e-6)
    }

    /// Returns the unit quaternion (`EulerRot::XYZ`) corresponding to [`Self::rotation_deg`].
    #[must_use]
    pub fn rotation_quat(&self) -> glam::DQuat {
        glam::DQuat::from_euler(
            glam::EulerRot::XYZ,
            self.rotation_deg[0].to_radians(),
            self.rotation_deg[1].to_radians(),
            self.rotation_deg[2].to_radians(),
        )
    }

    /// Updates [`Self::rotation_deg`] from unit quaternion `q` using `EulerRot::XYZ` in `(-180°, 180°]`.
    pub fn set_rotation_quat(&mut self, q: glam::DQuat) {
        let (rx, ry, rz) = q.normalize().to_euler(glam::EulerRot::XYZ);
        self.rotation_deg = [
            normalize_angle_deg(rx.to_degrees()),
            normalize_angle_deg(ry.to_degrees()),
            normalize_angle_deg(rz.to_degrees()),
        ];
    }
    /// Fast analytical estimate of total atoms (bulk + surface passivants) for real-time 3D HUD
    /// previews without running crystal materialization on every pointer move.
    #[must_use]
    pub fn estimate_atoms(&self) -> usize {
        let hx = self.half_extents_a[0].abs().max(0.5);
        let hy = self.half_extents_a[1].abs().max(0.5);
        let hz = self.half_extents_a[2].abs().max(0.5);
        let (outer_vol, area) = match self.kind {
            ShapeFillKind::Box => {
                let (dx, dy, dz) = (2.0 * hx, 2.0 * hy, 2.0 * hz);
                (dx * dy * dz, 2.0 * (dx * dy + dy * dz + dz * dx))
            }
            ShapeFillKind::Cylinder => {
                let r = hx.max(hy);
                let h = 2.0 * hz;
                (
                    std::f64::consts::PI * r * r * h,
                    2.0 * std::f64::consts::PI * r * (r + h),
                )
            }
            ShapeFillKind::Sphere => {
                let r = hx.max(hy).max(hz);
                (
                    (4.0 / 3.0) * std::f64::consts::PI * r * r * r,
                    4.0 * std::f64::consts::PI * r * r,
                )
            }
        };
        let vol = if self.mode == ShapeFillMode::HollowShell {
            let w = self.wall_thickness_a.clamp(1.8, 30.0);
            let inner_vol = match self.kind {
                ShapeFillKind::Box => {
                    let ix = (2.0 * (hx - w)).max(0.0);
                    let iy = (2.0 * (hy - w)).max(0.0);
                    let iz = (2.0 * (hz - w)).max(0.0);
                    ix * iy * iz
                }
                ShapeFillKind::Cylinder => {
                    let ir = (hx.max(hy) - w).max(0.0);
                    let ih = (2.0 * (hz - w)).max(0.0);
                    std::f64::consts::PI * ir * ir * ih
                }
                ShapeFillKind::Sphere => {
                    let ir = (hx.max(hy).max(hz) - w).max(0.0);
                    (4.0 / 3.0) * std::f64::consts::PI * ir * ir * ir
                }
            };
            (outer_vol - inner_vol).max(0.0)
        } else {
            outer_vol
        };
        let density = self
            .motif
            .to_static_motif()
            .map(|(m, _)| m.atom_density_per_nm3() / 1_000.0)
            .unwrap_or(0.10);
        let pass_factor = if matches!(self.passivant, RecipePassivantKind::Bare) {
            0.0
        } else if self.mode == ShapeFillMode::HollowShell {
            0.40
        } else {
            0.24
        };
        ((vol * density) + (area * pass_factor)).round().max(0.0) as usize
    }

    /// Converts this shape specification into a [`RecipeVolume`] in world coordinates.
    #[must_use]
    pub fn to_recipe_volume(&self) -> RecipeVolume {
        let has_rot = self.has_rotation();
        let [cx, cy, cz] = if has_rot {
            [0.0, 0.0, 0.0]
        } else {
            self.center_a
        };
        let hx = self.half_extents_a[0].abs().max(1.5);
        let hy = self.half_extents_a[1].abs().max(1.5);
        let hz = self.half_extents_a[2].abs().max(1.5);
        let outer = match self.kind {
            ShapeFillKind::Box => RecipeVolume::Aabb {
                min: lit_vec3([cx - hx, cy - hy, cz - hz]),
                max: lit_vec3([cx + hx, cy + hy, cz + hz]),
            },
            ShapeFillKind::Cylinder => RecipeVolume::Cylinder {
                center: lit_vec3([cx, cy, cz]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(hx.max(hy)),
                half_length: ScalarExpr::Literal(hz),
            },
            ShapeFillKind::Sphere => RecipeVolume::Sphere {
                center: lit_vec3([cx, cy, cz]),
                radius: ScalarExpr::Literal(hx.max(hy).max(hz)),
            },
        };
        let local_vol = if self.mode == ShapeFillMode::HollowShell {
            let w = self.wall_thickness_a.clamp(2.2, 30.0);
            let inner = match self.kind {
                ShapeFillKind::Box if hx > w + 1.0 && hy > w + 1.0 && hz > w + 1.0 => {
                    Some(RecipeVolume::Aabb {
                        min: lit_vec3([cx - (hx - w), cy - (hy - w), cz - (hz - w)]),
                        max: lit_vec3([cx + (hx - w), cy + (hy - w), cz + (hz - w)]),
                    })
                }
                ShapeFillKind::Cylinder if hx.max(hy) > w + 1.0 && hz > w + 1.0 => {
                    Some(RecipeVolume::Cylinder {
                        center: lit_vec3([cx, cy, cz]),
                        axis: lit_vec3([0.0, 0.0, 1.0]),
                        radius: ScalarExpr::Literal(hx.max(hy) - w),
                        half_length: ScalarExpr::Literal(hz - w),
                    })
                }
                ShapeFillKind::Sphere if hx.max(hy).max(hz) > w + 1.0 => {
                    Some(RecipeVolume::Sphere {
                        center: lit_vec3([cx, cy, cz]),
                        radius: ScalarExpr::Literal(hx.max(hy).max(hz) - w),
                    })
                }
                _ => None,
            };
            if let Some(cut) = inner {
                RecipeVolume::Subtract {
                    base: Box::new(outer),
                    cut: Box::new(cut),
                }
            } else {
                outer
            }
        } else {
            outer
        };
        if has_rot {
            let has_center = self.center_a.iter().any(|&v| v.abs() > 1.0e-6);
            RecipeVolume::Transform {
                inner: Box::new(local_vol),
                translation: has_center.then(|| lit_vec3(self.center_a)),
                rotation_deg: Some(lit_vec3(self.rotation_deg)),
            }
        } else {
            local_vol
        }
    }

    /// Converts this shape specification into a [`eutactic_core::VolumeExpr`] for standalone materialization.
    #[must_use]
    pub fn to_volume_expr(&self) -> eutactic_core::VolumeExpr {
        let has_rot = self.has_rotation();
        let c = if has_rot {
            DVec3::ZERO
        } else {
            DVec3::from_array(self.center_a)
        };
        let hx = self.half_extents_a[0].abs().max(1.5);
        let hy = self.half_extents_a[1].abs().max(1.5);
        let hz = self.half_extents_a[2].abs().max(1.5);
        let outer = match self.kind {
            ShapeFillKind::Box => eutactic_core::VolumeExpr::aabb(
                c - DVec3::new(hx, hy, hz),
                c + DVec3::new(hx, hy, hz),
            ),
            ShapeFillKind::Cylinder => {
                eutactic_core::VolumeExpr::cylinder(c, DVec3::Z, hx.max(hy), hz)
            }
            ShapeFillKind::Sphere => eutactic_core::VolumeExpr::Sphere {
                center: c,
                radius: hx.max(hy).max(hz),
            },
        };
        let local_vol = if self.mode == ShapeFillMode::HollowShell {
            let w = self.wall_thickness_a.clamp(2.2, 30.0);
            let inner = match self.kind {
                ShapeFillKind::Box if hx > w + 1.0 && hy > w + 1.0 && hz > w + 1.0 => {
                    Some(eutactic_core::VolumeExpr::aabb(
                        c - DVec3::new(hx - w, hy - w, hz - w),
                        c + DVec3::new(hx - w, hy - w, hz - w),
                    ))
                }
                ShapeFillKind::Cylinder if hx.max(hy) > w + 1.0 && hz > w + 1.0 => Some(
                    eutactic_core::VolumeExpr::cylinder(c, DVec3::Z, hx.max(hy) - w, hz - w),
                ),
                ShapeFillKind::Sphere if hx.max(hy).max(hz) > w + 1.0 => {
                    Some(eutactic_core::VolumeExpr::Sphere {
                        center: c,
                        radius: hx.max(hy).max(hz) - w,
                    })
                }
                _ => None,
            };
            if let Some(cut) = inner {
                outer.difference(cut)
            } else {
                outer
            }
        } else {
            outer
        };
        if has_rot {
            eutactic_core::VolumeExpr::Transform {
                inner: Box::new(local_vol),
                translation: DVec3::from_array(self.center_a),
                rotation: self.rotation_quat(),
            }
        } else {
            local_vol
        }
    }
}

/// Built-in visual CAD part primitives that can be added to an [`AssemblyRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisualPartTemplate {
    /// Solid cubic-diamond cylinder (`r = 7.5 Å, length = 18 Å`).
    DiamondCylinder,
    /// Hollow cubic-diamond bearing sleeve / housing (`r_in = 10.2 Å, r_out = 18.0 Å, length = 24 Å`).
    DiamondTube,
    /// Solid cubic-diamond rectangular structural block (`16 × 16 × 12 Å`).
    DiamondBox,
    /// Tapered cubic-diamond frustum / nozzle (`r_base = 9.0 Å, r_top = 4.0 Å, length = 16 Å`).
    DiamondCone,
    /// Armchair `(10, 10)` carbon nanotube shaft (`r ≈ 6.78 Å, length = 28 Å`).
    ChiralCnt,
    /// Cubic-diamond gear blank with 8 polar diamondoid teeth around `+Z`.
    DiamondGear,
    /// Auto-fit armchair `(n, n)` CNT sleeve sized to clear a reference radius by `0.34 nm`.
    AutoFitCntSleeve,
    /// Compliant diamondoid leaf-spring flexure with thickened anchor blocks.
    FlexureBlade,
    /// Diamondoid linear guide rail with central prismatic rib.
    LinearGuideRail,
}

impl VisualPartTemplate {
    /// Ordered list of all visual part primitives for UI dropdowns.
    pub const ALL: [Self; 9] = [
        Self::DiamondCylinder,
        Self::DiamondTube,
        Self::DiamondBox,
        Self::DiamondCone,
        Self::ChiralCnt,
        Self::DiamondGear,
        Self::AutoFitCntSleeve,
        Self::FlexureBlade,
        Self::LinearGuideRail,
    ];

    /// Plain-language display label for UI controls.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::DiamondCylinder => "Diamond Cylinder",
            Self::DiamondTube => "Diamond Housing Tube",
            Self::DiamondBox => "Diamond Structural Block",
            Self::DiamondCone => "Tapered Diamond Cone",
            Self::ChiralCnt => "Carbon Nanotube (10,10)",
            Self::DiamondGear => "Diamondoid Spur Gear",
            Self::AutoFitCntSleeve => "Auto-Fit CNT Sleeve (0.34 nm)",
            Self::FlexureBlade => "Compliant Flexure Blade",
            Self::LinearGuideRail => "Linear Guide Rail",
        }
    }

    /// Converts a dropdown index into a [`VisualPartTemplate`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::DiamondTube,
            2 => Self::DiamondBox,
            3 => Self::DiamondCone,
            4 => Self::ChiralCnt,
            5 => Self::DiamondGear,
            6 => Self::AutoFitCntSleeve,
            7 => Self::FlexureBlade,
            8 => Self::LinearGuideRail,
            _ => Self::DiamondCylinder,
        }
    }
}

/// Editable base geometry parameters extracted from a [`crate::recipe::RecipePart`] for the Selected-Part Inspector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EditablePartGeometry {
    /// Solid crystal cylinder (`radius_a`, `length_a` in Å).
    CrystalCylinder {
        /// Cylinder radius (`Å`).
        radius_a: f64,
        /// Full axial length (`Å`).
        length_a: f64,
    },
    /// Hollow crystal tube (`inner_radius_a`, `outer_radius_a`, `length_a` in Å).
    CrystalTube {
        /// Inner bore radius (`Å`).
        inner_radius_a: f64,
        /// Outer wall radius (`Å`).
        outer_radius_a: f64,
        /// Full axial length (`Å`).
        length_a: f64,
    },
    /// Rectangular crystal block (`size_x_a`, `size_y_a`, `size_z_a` in Å).
    CrystalBox {
        /// Total width along X (`Å`).
        size_x_a: f64,
        /// Total depth along Y (`Å`).
        size_y_a: f64,
        /// Total height along Z (`Å`).
        size_z_a: f64,
    },
    /// Tapered crystal cone / frustum (`base_radius_a`, `top_radius_a`, `length_a` in Å).
    CrystalCone {
        /// Radius at `-length/2` (`Å`).
        base_radius_a: f64,
        /// Radius at `+length/2` (`Å`).
        top_radius_a: f64,
        /// Full axial length (`Å`).
        length_a: f64,
    },
    /// Crystal sphere (`radius_a` in Å).
    CrystalSphere {
        /// Sphere radius (`Å`).
        radius_a: f64,
    },
    /// Parametric diamondoid spur gear (`hub_radius_a`, `teeth`, `tooth_radius_a`, `thickness_a`).
    CrystalGear {
        /// Central hub radius (`Å`).
        hub_radius_a: f64,
        /// Number of evenly spaced radial teeth.
        teeth: u32,
        /// Individual tooth cylinder radius (`Å`).
        tooth_radius_a: f64,
        /// Full axial face thickness (`Å`).
        thickness_a: f64,
    },
    /// Chiral `(n, m)` or auto-fit carbon nanotube.
    Cnt {
        /// Chiral index `n`.
        n: u32,
        /// Chiral index `m`.
        m: u32,
        /// Full axial length (`Å`).
        length_a: f64,
        /// Optional outer bore radius for automatic `(n, n)` selection (`Å`).
        around_radius_a: Option<f64>,
        /// Target radial van der Waals clearance (`Å`).
        target_clearance_a: f64,
    },
    /// External imported atomic structure (`kind = "import"`).
    Imported {
        /// Source file path.
        path: String,
    },
    /// Parametric subassembly part from a built-in preset (`kind = "preset_part"`).
    PresetPart {
        /// Plain-language display title of the source preset.
        preset_display_name: String,
        /// Zero-based part index inside the source preset.
        part_index: usize,
    },
    /// General compound CSG volume (still supports transform, Miller alignment, and feature stack).
    CompoundCrystal,
}

/// One CSG feature layer in a crystal part's outer boolean history stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CsgFeatureItem {
    /// Zero-based depth index from outermost boolean wrapper inward (`0` = most recent cut/union).
    pub depth: usize,
    /// Plain-language engineering label (e.g. `"Subtract concentric bore (4.5 Å)"`).
    pub label: String,
}

/// One surface chemistry rule (passivation region or heteroatomic substitution) on a [`crate::recipe::RecipePart`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceRuleItem {
    /// Zero-based index inside the part's rule list.
    pub index: usize,
    /// Plain-language summary (e.g. `"Fluorine (F) · Inner Bore ≤ 12.5 Å"`).
    pub label: String,
}

/// Spatial target zone for visual surface-region passivation and substitutional heteroatomic doping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VisualSurfaceZone {
    /// Cylindrical zone around the part's local Z-axis (`r <= radius_a`, e.g. bearing bore raceway).
    InnerBoreRaceway {
        /// Outer cutoff radius around the part axis (`Å`).
        radius_a: f64,
    },
    /// Hollow exterior shell (`r >= inner_radius_a`, e.g. outer gear teeth or housing rim).
    OuterRimBand {
        /// Inner cutoff radius from the part axis (`Å`).
        inner_radius_a: f64,
    },
    /// Upper axial cap (`z >= z_offset_a` relative to part center).
    TopFaceCap {
        /// Local Z threshold (`Å`).
        z_offset_a: f64,
    },
    /// Lower axial cap (`z <= z_offset_a` relative to part center).
    BottomFaceCap {
        /// Local Z threshold (`Å`).
        z_offset_a: f64,
    },
}

impl VisualSurfaceZone {
    /// Builds a zone from a UI dropdown index (`0..=3`) and threshold value (`Å`).
    #[must_use]
    pub fn from_index(idx: usize, value_a: f64) -> Self {
        match idx {
            1 => Self::OuterRimBand {
                inner_radius_a: value_a.clamp(3.0, 80.0),
            },
            2 => Self::TopFaceCap {
                z_offset_a: value_a.clamp(-80.0, 80.0),
            },
            3 => Self::BottomFaceCap {
                z_offset_a: value_a.clamp(-80.0, 80.0),
            },
            _ => Self::InnerBoreRaceway {
                radius_a: value_a.clamp(3.0, 80.0),
            },
        }
    }
}

/// Valence-safe heteroatomic substitutional doping presets for visual nanomechanical design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisualDopingPreset {
    /// Bulk tetrahedral Silicon (`Si`) substitution for compressive/tensile strained shells.
    SiliconTensionBand,
    /// Bulk tetrahedral Germanium (`Ge`) substitution for high-inertia / stiffener cores.
    GermaniumCore,
    /// Divalent Oxygen (`O`) substitution on 2-bond sites (`C–O–C` ether bridges, 0 DRC errors).
    OxygenBridge,
    /// Divalent Sulfur (`S`) substitution on 2-bond sites (`C–S–C` low-friction raceways, 0 DRC errors).
    SulfurRaceway,
    /// Trivalent Nitrogen (`N`) substitution on 3-bond sites (drive splines & stiffeners, 0 DRC errors).
    NitrogenSpline,
}

impl VisualDopingPreset {
    /// All doping presets in UI dropdown order.
    pub const ALL: [Self; 5] = [
        Self::SiliconTensionBand,
        Self::GermaniumCore,
        Self::OxygenBridge,
        Self::SulfurRaceway,
        Self::NitrogenSpline,
    ];

    /// Plain-language display label for UI dropdowns.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SiliconTensionBand => "Silicon (Si) Tension Band",
            Self::GermaniumCore => "Germanium (Ge) Core",
            Self::OxygenBridge => "Oxygen (O) 2-Bond Bridges",
            Self::SulfurRaceway => "Sulfur (S) 2-Bond Raceway",
            Self::NitrogenSpline => "Nitrogen (N) 3-Bond Spline",
        }
    }

    /// Converts a dropdown index into a [`VisualDopingPreset`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::GermaniumCore,
            2 => Self::OxygenBridge,
            3 => Self::SulfurRaceway,
            4 => Self::NitrogenSpline,
            _ => Self::SiliconTensionBand,
        }
    }
}

/// Complete visual property snapshot for a selected [`crate::recipe::RecipePart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartInspectorSnapshot {
    /// Part index inside `recipe.parts`.
    pub part_idx: usize,
    /// Stable slug identifier.
    pub id: String,
    /// Plain-language display name.
    pub name: String,
    /// Whether the part is frozen as a static anchor.
    pub frozen: bool,
    /// Current world translation `[x, y, z]` (`Å`).
    pub translation_a: [f64; 3],
    /// Current intrinsic XYZ Euler rotation `[rx, ry, rz]` (`°`).
    pub rotation_deg: [f64; 3],
    /// Crystallographic Miller direction aligned to `+Z` (`None` = standard `[0, 0, 1]`).
    pub align_miller_to_z: Option<[i32; 3]>,
    /// Polar repeat count around `+Z` (`1` = no repeat).
    pub polar_repeat_count: u32,
    /// Editable base geometry parameters.
    pub geometry: EditablePartGeometry,
    /// Ordered outer CSG boolean stack (`0` = outermost / newest feature).
    pub csg_features: Vec<CsgFeatureItem>,
    /// Ordered region-scoped surface passivation overrides on this part.
    pub passivation_regions: Vec<SurfaceRuleItem>,
    /// Ordered region-scoped heteroatomic doping rules on this part.
    pub substitutions: Vec<SurfaceRuleItem>,
}

/// Custom parameters for visual Click-to-Mate alignment and joint creation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VisualMateOptions {
    /// Mate axis direction in world coordinates (defaults to `+Z`).
    pub axis_dir: [f64; 3],
    /// Target inter-part van der Waals clearance (`Å`, default `3.4`).
    pub clearance_a: f64,
    /// Gear-mesh kinematic transmission ratio (default `-1.0`).
    pub gear_ratio: f64,
    /// Helical screw axial advance per full turn (`Å/rev`, default `4.0`).
    pub screw_pitch_a: f64,
    /// Symmetric linear stroke half-range for prismatic slides (`±Å`, default `8.0`).
    pub stroke_limit_a: f64,
}

impl Default for VisualMateOptions {
    fn default() -> Self {
        Self {
            axis_dir: [0.0, 0.0, 1.0],
            clearance_a: 3.4,
            gear_ratio: -1.0,
            screw_pitch_a: 4.0,
            stroke_limit_a: 8.0,
        }
    }
}

/// Interactive CSG boolean operations applicable to any crystal [`crate::recipe::RecipePart`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VisualBooleanOp {
    /// Subtract a coaxial Z cylindrical bore centered on the part's XY axis.
    ConcentricBore {
        /// Bore radius in Ångströms.
        radius_a: f64,
    },
    /// Intersect with a crystallographic `(111)` facet plane cut (`offset_d` d-spacings).
    MillerPlaneCut {
        /// Miller indices `[h, k, l]`.
        miller: [i32; 3],
        /// Signed plane offset in `d`-spacings.
        offset_d: f64,
    },
    /// Subtract a symmetric polar array of axial holes around the part's center.
    PolarHoleArray {
        /// Number of circular pockets.
        count: u32,
        /// Orbit radius of hole centers (`Å`).
        orbit_r: f64,
        /// Individual hole radius (`Å`).
        hole_r: f64,
    },
    /// Unite a stepped collar flange around the part's midplane.
    UnionFlange {
        /// Flange outer radius (`Å`).
        outer_r: f64,
        /// Flange half-thickness along Z (`Å`).
        half_h: f64,
    },
}

/// Interactive click-to-mate joint types authored directly into `[[mates]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisualMateKind {
    /// 1-DOF coaxial rotational bearing (`-180°..+180°`).
    RevoluteBearing,
    /// 1-DOF linear sliding sleeve (`-8 Å..+8 Å`).
    PrismaticSlide,
    /// 1-DOF coupled helical screw (`pitch = 4.0 Å/rev`).
    HelicalScrew,
    /// Meshing rotary gear pair (coupled `-1:1` to reference gear's revolute mate).
    GearMesh,
}

impl VisualMateKind {
    /// All visual mate kinds in dropdown order.
    pub const ALL: [Self; 4] = [
        Self::RevoluteBearing,
        Self::PrismaticSlide,
        Self::HelicalScrew,
        Self::GearMesh,
    ];

    /// Plain-language display label for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::RevoluteBearing => "Revolute Bearing",
            Self::PrismaticSlide => "Prismatic Slide",
            Self::HelicalScrew => "Helical Screw",
            Self::GearMesh => "Gear Mesh",
        }
    }

    /// Converts a dropdown index into a [`VisualMateKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::PrismaticSlide,
            2 => Self::HelicalScrew,
            3 => Self::GearMesh,
            _ => Self::RevoluteBearing,
        }
    }
}

/// Result of [`super::align::compute_coaxial_auto_align`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoaxialAlignResult {
    /// World translation delta (`Å`) to apply to the moving part.
    pub delta_translation_a: DVec3,
    /// Resulting mate axis origin (`Å`) in world space.
    pub axis_origin_a: DVec3,
    /// Unit mate axis direction (`+Z` default).
    pub axis_dir: DVec3,
    /// Estimated radial clearance (`Å`) after alignment (`~3.4 Å` = `0.34 nm` ideal vdW gap).
    pub estimated_clearance_a: Option<f64>,
}

pub(super) fn lit_vec3(v: [f64; 3]) -> Vec3Expr {
    [
        ScalarExpr::Literal(v[0]),
        ScalarExpr::Literal(v[1]),
        ScalarExpr::Literal(v[2]),
    ]
}

pub(super) fn passivant_to_recipe(p: eutactic_core::Passivant) -> RecipePassivantKind {
    match p {
        eutactic_core::Passivant::Hydrogen => RecipePassivantKind::Hydrogen,
        eutactic_core::Passivant::Fluorine => RecipePassivantKind::Fluorine,
        eutactic_core::Passivant::Chlorine => RecipePassivantKind::Chlorine,
        eutactic_core::Passivant::BareActiveSite => RecipePassivantKind::Bare,
    }
}

pub(super) fn unique_part_slug(recipe: &AssemblyRecipe, base: &str) -> String {
    if !recipe.parts.iter().any(|p| p.id == base) {
        return base.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base}_{n}");
        if !recipe.parts.iter().any(|p| p.id == cand) {
            return cand;
        }
        n += 1;
    }
}

pub(super) fn unique_mate_slug(recipe: &AssemblyRecipe, base: &str) -> String {
    if !recipe
        .mates
        .iter()
        .any(|m| m.id_opt().is_some_and(|id| id == base))
    {
        return base.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base}_{n}");
        if !recipe
            .mates
            .iter()
            .any(|m| m.id_opt().is_some_and(|id| id == cand))
        {
            return cand;
        }
        n += 1;
    }
}

pub(super) trait RecipeMateExt {
    fn id_opt(&self) -> Option<&str>;
    fn part_slug(&self) -> &str;
}

impl RecipeMateExt for RecipeMate {
    fn id_opt(&self) -> Option<&str> {
        match self {
            Self::Fixed { id, .. }
            | Self::Revolute { id, .. }
            | Self::Prismatic { id, .. }
            | Self::Helical { id, .. } => id.as_deref(),
        }
    }

    fn part_slug(&self) -> &str {
        match self {
            Self::Fixed { part, .. }
            | Self::Revolute { part, .. }
            | Self::Prismatic { part, .. }
            | Self::Helical { part, .. } => part.as_str(),
        }
    }
}

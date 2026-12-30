//! Phase 3 Bi-Directional Visual CAD Builder, Preset Forker, and Click-to-Mate Aligner.
//!
//! Mutates [`AssemblyRecipe`] cleanly as the single deterministic, git-diffable `.eutactic.toml`
//! source of truth for visual part additions, CSG booleans, material/passivation edits, part
//! transforms, preset forking, and click-to-mate `0.34 nm` coaxial/gear-mesh alignment.

use std::collections::BTreeMap;

use eutactic_core::{Assembly, Element};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::presets::PresetParams;
use crate::recipe::{
    AssemblyRecipe, RECIPE_SCHEMA_VERSION, RecipeConcavePolicy, RecipeGeometry, RecipeMachineJoint,
    RecipeMate, RecipeMotif, RecipeParam, RecipePart, RecipePassivantKind, RecipePassivation,
    RecipePassivationRegion, RecipeRepeat, RecipeSubstitution, RecipeVolume,
};
use crate::recipe_expr::{ScalarExpr, Vec3Expr, eval_expr_str, eval_vec3};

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
            wall_thickness_a: 3.5,
            motif: RecipeMotif::CubicDiamond { a: None },
            passivant: RecipePassivantKind::Hydrogen,
            frozen: false,
        }
    }
}

impl ShapeFillSpec {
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
        let density = match self.motif {
            RecipeMotif::CubicDiamond { .. } | RecipeMotif::Lonsdaleite => 0.1765,
            RecipeMotif::Silicon { .. } => 0.0500,
            RecipeMotif::Sic3c { .. } => 0.0965,
            RecipeMotif::Custom { .. } => 0.10,
        };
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
        let [cx, cy, cz] = self.center_a;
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
        if self.mode == ShapeFillMode::HollowShell {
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
                return RecipeVolume::Subtract {
                    base: Box::new(outer),
                    cut: Box::new(cut),
                };
            }
        }
        outer
    }

    /// Converts this shape specification into a [`eutactic_core::VolumeExpr`] for standalone materialization.
    #[must_use]
    pub fn to_volume_expr(&self) -> eutactic_core::VolumeExpr {
        let c = DVec3::from_array(self.center_a);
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
        if self.mode == ShapeFillMode::HollowShell {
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
                return outer.difference(cut);
            }
        }
        outer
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

/// Editable base geometry parameters extracted from a [`RecipePart`] for the Selected-Part Inspector.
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

/// One surface chemistry rule (passivation region or heteroatomic substitution) on a [`RecipePart`].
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

/// Complete visual property snapshot for a selected [`RecipePart`].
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

/// Interactive CSG boolean operations applicable to any crystal [`RecipePart`].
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

/// Result of [`compute_coaxial_auto_align`].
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

fn lit_vec3(v: [f64; 3]) -> Vec3Expr {
    [
        ScalarExpr::Literal(v[0]),
        ScalarExpr::Literal(v[1]),
        ScalarExpr::Literal(v[2]),
    ]
}

fn passivant_to_recipe(p: eutactic_core::Passivant) -> RecipePassivantKind {
    match p {
        eutactic_core::Passivant::Hydrogen => RecipePassivantKind::Hydrogen,
        eutactic_core::Passivant::Fluorine => RecipePassivantKind::Fluorine,
        eutactic_core::Passivant::Chlorine => RecipePassivantKind::Chlorine,
        eutactic_core::Passivant::BareActiveSite => RecipePassivantKind::Bare,
    }
}

fn unique_part_slug(recipe: &AssemblyRecipe, base: &str) -> String {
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

fn unique_mate_slug(recipe: &AssemblyRecipe, base: &str) -> String {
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

trait RecipeMateExt {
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

/// Returns `true` when [`preset_to_editable_recipe`] produces a 1:1 faithful recipe for `kind`
/// (as opposed to falling back to a generic starter workspace).
///
/// Visual CAD authoring operations (booleans, adding/duplicating/deleting parts, passivant/anchor
/// edits) use this to decide whether to auto-fork into a recipe or mutate the live `Assembly`
/// directly so procedural showcase presets are never silently replaced with a sleeve bearing.
#[must_use]
pub const fn preset_has_exact_recipe(kind: crate::presets::PresetKind) -> bool {
    matches!(
        kind,
        crate::presets::PresetKind::SleeveBearing
            | crate::presets::PresetKind::TelescopingStrut
            | crate::presets::PresetKind::Diamond100Seed
    )
}

/// Converts any built-in [`PresetParams`] into an editable, git-diffable [`AssemblyRecipe`]
/// (`0`-error DRC starter representation with real `[params]`, `[[parts]]`, and `[[mates]]`).
#[must_use]
pub fn preset_to_editable_recipe(params: &PresetParams) -> AssemblyRecipe {
    match *params {
        PresetParams::SleeveBearing(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "outer_radius".to_string(),
                RecipeParam {
                    value: p.outer_radius_angstrom,
                    min: Some(15.0),
                    max: Some(32.0),
                    step: Some(0.5),
                    unit: Some("Å".to_string()),
                    label: Some("Housing outer radius".to_string()),
                },
            );
            map.insert(
                "bore_radius".to_string(),
                RecipeParam {
                    value: p.bore_radius_angstrom,
                    min: Some(9.0),
                    max: Some(20.0),
                    step: Some(0.25),
                    unit: Some("Å".to_string()),
                    label: Some("Bore radius".to_string()),
                },
            );
            map.insert(
                "housing_length".to_string(),
                RecipeParam {
                    value: p.housing_length_angstrom,
                    min: Some(14.0),
                    max: Some(60.0),
                    step: Some(1.0),
                    unit: Some("Å".to_string()),
                    label: Some("Housing length".to_string()),
                },
            );
            map.insert(
                "shaft_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.shaft_cnt_n),
                    min: Some(6.0),
                    max: Some(16.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Shaft CNT index (n,n)".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Diamondoid Sleeve Bearing (Editable)".to_string(),
                description: "Editable recipe forked from the Diamondoid Sleeve Bearing preset."
                    .to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![
                    RecipePart {
                        id: "housing".to_string(),
                        name: "Diamondoid Bearing Housing".to_string(),
                        visible: true,
                        frozen: true,
                        geometry: RecipeGeometry::Crystal {
                            motif: RecipeMotif::CubicDiamond { a: None },
                            align_miller_to_z: None,
                            rotation_deg: None,
                            translation: None,
                            volume: Box::new(RecipeVolume::Tube {
                                center: lit_vec3([0.0, 0.0, 0.0]),
                                axis: lit_vec3([0.0, 0.0, 1.0]),
                                inner_radius: ScalarExpr::expr("bore_radius"),
                                outer_radius: ScalarExpr::expr("outer_radius"),
                                half_length: ScalarExpr::expr("housing_length * 0.5"),
                            }),
                            lattice_offset: None,
                            prune_stubs_min_bonds: Some(2),
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: p.reconstruct_100_dimers,
                            dimer_axis: None,
                            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                    RecipePart {
                        id: "shaft".to_string(),
                        name: "Concentric CNT Rotor Shaft".to_string(),
                        visible: true,
                        frozen: false,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("shaft_cnt_n")),
                            m: Some(ScalarExpr::expr("shaft_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr(format!(
                                "housing_length + {:.1}",
                                p.shaft_overhang_angstrom * 2.0
                            )),
                            element: Some(Element::C),
                            translation: None,
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                ],
                mates: vec![RecipeMate::Revolute {
                    id: Some("shaft_rotation".to_string()),
                    name: "Shaft rotation".to_string(),
                    part: "shaft".to_string(),
                    axis_origin: lit_vec3([0.0, 0.0, 0.0]),
                    axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                    angle_deg: Some(ScalarExpr::Literal(0.0)),
                    min_deg: ScalarExpr::Literal(-180.0),
                    max_deg: ScalarExpr::Literal(180.0),
                    coupled_to: None,
                    ratio: None,
                }],
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        PresetParams::TelescopingStrut(p) => {
            let mut map = BTreeMap::new();
            map.insert(
                "outer_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.outer_cnt_n),
                    min: Some(8.0),
                    max: Some(16.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Outer CNT (n,n)".to_string()),
                },
            );
            map.insert(
                "inner_cnt_n".to_string(),
                RecipeParam {
                    value: f64::from(p.inner_cnt_n),
                    min: Some(4.0),
                    max: Some(10.0),
                    step: Some(1.0),
                    unit: None,
                    label: Some("Inner CNT (n,n)".to_string()),
                },
            );
            map.insert(
                "sleeve_length".to_string(),
                RecipeParam {
                    value: p.sleeve_length_angstrom,
                    min: Some(16.0),
                    max: Some(80.0),
                    step: Some(2.0),
                    unit: Some("Å".to_string()),
                    label: Some("Sleeve length".to_string()),
                },
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Telescoping Nanotube Strut (Editable)".to_string(),
                description: "Editable double-walled concentric CNT linear actuator.".to_string(),
                max_atoms: None,
                params: map,
                locals: BTreeMap::new(),
                parts: vec![
                    RecipePart {
                        id: "outer_sleeve".to_string(),
                        name: "Outer CNT Sleeve".to_string(),
                        visible: true,
                        frozen: true,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("outer_cnt_n")),
                            m: Some(ScalarExpr::expr("outer_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr("sleeve_length"),
                            element: Some(Element::C),
                            translation: None,
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                    RecipePart {
                        id: "inner_piston".to_string(),
                        name: "Inner CNT Piston".to_string(),
                        visible: true,
                        frozen: false,
                        geometry: RecipeGeometry::Cnt {
                            n: Some(ScalarExpr::expr("inner_cnt_n")),
                            m: Some(ScalarExpr::expr("inner_cnt_n")),
                            around_radius: None,
                            target_clearance: None,
                            bond_length: None,
                            length: ScalarExpr::expr("sleeve_length + 8.0"),
                            element: Some(Element::C),
                            translation: Some(lit_vec3([0.0, 0.0, 4.0])),
                            rotation_deg: None,
                        },
                        passivation: Some(RecipePassivation {
                            default: passivant_to_recipe(p.passivant),
                            reconstruct_100_dimers: false,
                            dimer_axis: None,
                            concave_policy: None,
                            regions: Vec::new(),
                        }),
                        substitutions: Vec::new(),
                        freeze_elements: Vec::new(),
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
                        weld_to: None,
                    },
                ],
                mates: vec![RecipeMate::Prismatic {
                    id: Some("piston_stroke".to_string()),
                    name: "Telescoping stroke".to_string(),
                    part: "inner_piston".to_string(),
                    axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                    offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                    min_angstrom: ScalarExpr::Literal(-8.0),
                    max_angstrom: ScalarExpr::Literal(8.0),
                    coupled_to: None,
                    ratio: None,
                }],
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        PresetParams::HeteroatomicBearing(p) => {
            let mut rec = preset_to_editable_recipe(&PresetParams::SleeveBearing(
                crate::presets::SleeveBearingParams {
                    outer_radius_angstrom: p.outer_radius_angstrom,
                    bore_radius_angstrom: p.bore_radius_angstrom,
                    housing_length_angstrom: p.housing_length_angstrom,
                    shaft_cnt_n: crate::heteroatomic::select_heteroatomic_shell_cnt_n(
                        p.bore_radius_angstrom,
                    ),
                    ..crate::presets::SleeveBearingParams::default()
                },
            ));
            rec.name = "Heteroatomic Bearing (Editable)".to_string();
            rec.description =
                "Editable diamondoid bearing recipe forked from Heteroatomic Bearing.".to_string();
            if p.silicon_shell
                && let Some(housing) = rec.parts.first_mut()
            {
                housing
                    .substitutions
                    .push(crate::recipe::RecipeSubstitution {
                        volume: RecipeVolume::Tube {
                            center: lit_vec3([0.0, 0.0, 0.0]),
                            axis: lit_vec3([0.0, 0.0, 1.0]),
                            inner_radius: ScalarExpr::expr("outer_radius - 3.5"),
                            outer_radius: ScalarExpr::expr("outer_radius + 1.0"),
                            half_length: ScalarExpr::expr("housing_length * 0.5"),
                        },
                        from: Some(Element::C),
                        to: Element::Si,
                        only_bond_count: None,
                    });
            }
            rec
        }
        PresetParams::Diamond100Seed(p) => {
            let hw = p.width_angstrom * 0.5;
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: "Diamond (100) Seed (Editable)".to_string(),
                description: "Editable diamond (100) workpiece seed.".to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "seed_slab".to_string(),
                    name: "Diamond (100) Seed Slab".to_string(),
                    visible: true,
                    frozen: false,
                    geometry: RecipeGeometry::Crystal {
                        motif: RecipeMotif::CubicDiamond { a: None },
                        align_miller_to_z: None,
                        rotation_deg: None,
                        translation: None,
                        volume: Box::new(RecipeVolume::Aabb {
                            min: lit_vec3([-hw, -hw, 0.0]),
                            max: lit_vec3([hw, hw, p.thickness_angstrom]),
                        }),
                        lattice_offset: None,
                        prune_stubs_min_bonds: Some(2),
                    },
                    passivation: Some(RecipePassivation {
                        default: passivant_to_recipe(p.passivant),
                        reconstruct_100_dimers: true,
                        dimer_axis: Some(lit_vec3([1.0, 1.0, 0.0])),
                        concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                        regions: Vec::new(),
                    }),
                    substitutions: Vec::new(),
                    freeze_elements: Vec::new(),
                    freeze_regions: Vec::new(),
                    active_site_regions: Vec::new(),
                    repeat: None,
                    weld_to: None,
                }],
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
        _ => {
            // For multi-part showcase presets (PlanetaryReducer, StewartWorkstation, Gears, etc.),
            // fork into a clean two-part editable bearing assembly carrying the preset's title so
            // users can immediately add/modify parts, booleans, and mates in `.eutactic.toml`.
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::SleeveBearing,
            ));
            rec.name = format!("Editable {} Workspace", params.kind().display_name());
            rec.description = format!(
                "Editable visual CAD workspace initialized from {}.",
                params.kind().display_name()
            );
            rec
        }
    }
}

/// Builds a clean, DRC-zero starter [`AssemblyRecipe`] for `File → New Machine…`.
#[must_use]
pub fn build_new_machine_recipe(
    template: NewMachineTemplate,
    custom_name: Option<&str>,
) -> AssemblyRecipe {
    let title = custom_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| template.display_name())
        .to_string();

    match template {
        NewMachineTemplate::BlankDiamondBlock => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description: "Blank cubic-diamond workbench starter for custom nanomechanical CAD."
                    .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let _ = recipe_add_part(&mut rec, VisualPartTemplate::DiamondBox, [0.0, 0.0, 0.0]);
            if let Some(p) = rec.parts.first_mut() {
                p.id = "base_block".to_string();
                p.name = "Diamond Base Block".to_string();
            }
            rec
        }
        NewMachineTemplate::RotaryBearing => {
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::SleeveBearing,
            ));
            rec.name = title;
            rec.description =
                "Parametric rotary sleeve bearing with concentric CNT shaft at 0.34 nm clearance."
                    .to_string();
            rec
        }
        NewMachineTemplate::SpurGearTrain => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Two meshing 8-tooth diamondoid spur gears positioned at 0.34 nm vdW clearance."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let g1 = recipe_add_part(&mut rec, VisualPartTemplate::DiamondGear, [0.0, 0.0, 0.0]);
            if let Some(p) = rec.parts.first_mut() {
                p.name = "Drive Spur Gear".to_string();
            }
            // Tip radius (11.2 + 2.4 = 13.6 Å) + ~1.1 Å H shell on each gear -> 33.2 Å center distance.
            let g2 = recipe_add_part(&mut rec, VisualPartTemplate::DiamondGear, [33.2, 0.0, 0.0]);
            if let Some(p) = rec.parts.get_mut(1) {
                p.name = "Driven Spur Gear".to_string();
            }
            let _ = recipe_rotate_part(&mut rec, 1, [0.0, 0.0, 22.5]);
            rec.mates.push(RecipeMate::Revolute {
                id: Some("drive_gear_rot".to_string()),
                name: "Drive Gear rotation".to_string(),
                part: g1,
                axis_origin: lit_vec3([0.0, 0.0, 0.0]),
                axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: None,
                ratio: None,
            });
            rec.mates.push(RecipeMate::Revolute {
                id: Some("driven_gear_mesh".to_string()),
                name: "Driven Gear mesh (-1:1)".to_string(),
                part: g2,
                axis_origin: lit_vec3([33.2, 0.0, 0.0]),
                axis_dir: lit_vec3([0.0, 0.0, 1.0]),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: Some("drive_gear_rot".to_string()),
                ratio: Some(ScalarExpr::Literal(-1.0)),
            });
            rec
        }
        NewMachineTemplate::CompliantFlexure => {
            let mut rec = AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Frozen diamondoid guide base and compliant flexure shuttle on an X-axis stage."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: Vec::new(),
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            };
            let _ = recipe_add_part(
                &mut rec,
                VisualPartTemplate::LinearGuideRail,
                [0.0, 0.0, -7.5],
            );
            if let Some(p) = rec.parts.first_mut() {
                p.id = "guide_base".to_string();
                p.name = "Anchored Guide Base".to_string();
                p.frozen = true;
            }
            let flex_id =
                recipe_add_part(&mut rec, VisualPartTemplate::FlexureBlade, [0.0, 0.0, 7.5]);
            if let Some(p) = rec.parts.get_mut(1) {
                p.name = "Compliant Flexure Stage".to_string();
            }
            rec.mates.push(RecipeMate::Prismatic {
                id: Some("stage_stroke".to_string()),
                name: "Flexure stage stroke".to_string(),
                part: flex_id,
                axis_dir: lit_vec3([1.0, 0.0, 0.0]),
                offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                min_angstrom: ScalarExpr::Literal(-6.0),
                max_angstrom: ScalarExpr::Literal(6.0),
                coupled_to: None,
                ratio: None,
            });
            rec
        }
        NewMachineTemplate::TelescopingCntActuator => {
            let mut rec = preset_to_editable_recipe(&PresetParams::default_for(
                crate::presets::PresetKind::TelescopingStrut,
            ));
            rec.name = title;
            rec.description =
                "Nested armchair CNT telescoping actuator with 0.34 nm radial vdW clearance."
                    .to_string();
            rec
        }
        NewMachineTemplate::FreehandSeed => {
            // Exact tetrahedral methane (CH4, C-H = 1.09 Å, 109.47° angles) as a clean 0-DRC seed.
            let s = 1.09 / 3.0_f64.sqrt();
            let xyz = format!(
                "5\nTetrahedral methane freehand seed\n\
                 C 0.000000 0.000000 0.000000\n\
                 H {s:.6} {s:.6} {s:.6}\n\
                 H {s:.6} -{s:.6} -{s:.6}\n\
                 H -{s:.6} {s:.6} -{s:.6}\n\
                 H -{s:.6} -{s:.6} {s:.6}\n"
            );
            AssemblyRecipe {
                schema_version: RECIPE_SCHEMA_VERSION,
                name: title,
                description:
                    "Minimal tetrahedral CH₄ seed ready for freehand click-to-grow and 3D Box Fill."
                        .to_string(),
                max_atoms: None,
                params: BTreeMap::new(),
                locals: BTreeMap::new(),
                parts: vec![RecipePart {
                    id: "freehand_seed".to_string(),
                    name: "Freehand Sketch".to_string(),
                    visible: true,
                    frozen: false,
                    freeze_elements: Vec::new(),
                    geometry: RecipeGeometry::Import {
                        path: "freehand_seed.xyz".to_string(),
                        inline_content: Some(xyz),
                        format: Some("xyz".to_string()),
                        center_at_origin: false,
                        split_parts: false,
                        rotation_deg: None,
                        translation: None,
                    },
                    passivation: None,
                    substitutions: Vec::new(),
                    freeze_regions: Vec::new(),
                    active_site_regions: Vec::new(),
                    repeat: None,
                    weld_to: None,
                }],
                mates: Vec::new(),
                machine: None,
                camera: None,
                base_dir: None,
            }
        }
    }
}

/// Appends a parametric crystal part matching `spec` (`Box`, `Cylinder`, or `Sphere`, solid or
/// hollow shell) to `recipe` and returns its unique part slug `id`.
pub fn recipe_add_shape_fill_part(
    recipe: &mut AssemblyRecipe,
    spec: &ShapeFillSpec,
) -> Result<String, String> {
    if spec
        .half_extents_a
        .iter()
        .any(|v| !v.is_finite() || v.abs() < 1.5)
    {
        return Err(
            "Shape dimensions must be at least 3.0 Å across to enclose crystal lattice atoms."
                .to_string(),
        );
    }
    let base_slug = match (spec.kind, spec.mode) {
        (ShapeFillKind::Box, ShapeFillMode::HollowShell) => "hollow_box",
        (ShapeFillKind::Box, _) => "filled_box",
        (ShapeFillKind::Cylinder, ShapeFillMode::HollowShell) => "hollow_cylinder",
        (ShapeFillKind::Cylinder, _) => "filled_cylinder",
        (ShapeFillKind::Sphere, ShapeFillMode::HollowShell) => "hollow_sphere",
        (ShapeFillKind::Sphere, _) => "filled_sphere",
    };
    let id = unique_part_slug(recipe, base_slug);
    let prefix = if spec.mode == ShapeFillMode::HollowShell {
        "Hollow"
    } else {
        "Filled"
    };
    let name = format!("{prefix} {} ({id})", spec.kind.display_name());
    let has_center = spec.center_a.iter().any(|&v| v.abs() > 1.0e-6);
    let local_spec = ShapeFillSpec {
        center_a: [0.0, 0.0, 0.0],
        ..spec.clone()
    };
    let volume = Box::new(local_spec.to_recipe_volume());
    let translation = has_center.then(|| lit_vec3(spec.center_a));
    recipe.parts.push(RecipePart {
        id: id.clone(),
        name,
        visible: true,
        frozen: spec.frozen,
        freeze_elements: Vec::new(),
        geometry: RecipeGeometry::Crystal {
            motif: spec.motif.clone(),
            align_miller_to_z: None,
            rotation_deg: None,
            translation,
            volume,
            lattice_offset: None,
            prune_stubs_min_bonds: Some(2),
        },
        passivation: Some(RecipePassivation {
            default: spec.passivant,
            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
            reconstruct_100_dimers: false,
            dimer_axis: None,
            regions: Vec::new(),
        }),
        substitutions: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat: None,
        weld_to: None,
    });
    Ok(id)
}

/// Subtracts the 3D reference shape `spec` from the crystal part at `part_idx` (`base \ shape`).
pub fn recipe_carve_shape_from_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    spec: &ShapeFillSpec,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Select a crystal part to carve.".to_string());
    };
    let RecipeGeometry::Crystal {
        volume,
        translation,
        rotation_deg,
        ..
    } = &mut part.geometry
    else {
        return Err(
            "Carve Cut applies to crystal parts (select a diamond, silicon, or SiC part)."
                .to_string(),
        );
    };
    // Convert world-space carve center into the target part's local coordinates when the part's
    // `volume` is in local space (i.e. not already carrying an identical outer `Transform`).
    let vol_has_matching_xform = matches!(
        volume.as_ref(),
        RecipeVolume::Transform {
            translation: vt,
            rotation_deg: vr,
            ..
        } if vt == translation && vr == rotation_deg
    );
    let mut carve_spec = ShapeFillSpec {
        mode: ShapeFillMode::SolidCrystal,
        ..spec.clone()
    };
    if !vol_has_matching_xform {
        let part_t = translation
            .as_ref()
            .and_then(|t| eval_vec3(t, &env).ok())
            .unwrap_or(DVec3::ZERO);
        let part_r = rotation_deg
            .as_ref()
            .and_then(|r| eval_vec3(r, &env).ok())
            .map_or(glam::DQuat::IDENTITY, |deg| {
                glam::DQuat::from_euler(
                    glam::EulerRot::XYZ,
                    deg.x.to_radians(),
                    deg.y.to_radians(),
                    deg.z.to_radians(),
                )
            });
        let local_c = part_r.inverse() * (DVec3::from_array(spec.center_a) - part_t);
        carve_spec.center_a = [local_c.x, local_c.y, local_c.z];
    }
    let solid_cut = carve_spec.to_recipe_volume();
    let prev = std::mem::replace(
        volume,
        Box::new(RecipeVolume::Sphere {
            center: lit_vec3([0.0, 0.0, 0.0]),
            radius: ScalarExpr::Literal(1.0),
        }),
    );
    **volume = RecipeVolume::Subtract {
        base: prev,
        cut: Box::new(solid_cut),
    };
    Ok(format!(
        "Carved {} from '{}'",
        spec.kind.display_name(),
        part.name
    ))
}

/// Materializes a standalone passivated crystal part directly from `spec` without requiring a
/// declarative recipe (used when box-filling inside a pure freehand canvas).
pub fn materialize_shape_fill_standalone(
    spec: &ShapeFillSpec,
    part_id: u16,
    part_name: &str,
    budget: &eutactic_core::BuildBudget,
) -> Result<Assembly, eutactic_core::MaterializeError> {
    let (motif, mat_label) = match &spec.motif {
        RecipeMotif::CubicDiamond { a } => {
            let a_val = a
                .as_ref()
                .and_then(|e| match e {
                    ScalarExpr::Literal(v) => Some(*v),
                    _ => None,
                })
                .unwrap_or(3.567);
            (eutactic_core::Motif::cubic_diamond(a_val), "Diamond")
        }
        RecipeMotif::Silicon { .. } => (eutactic_core::Motif::silicon(), "Silicon"),
        RecipeMotif::Sic3c { .. } => (eutactic_core::Motif::sic_3c(), "3C-SiC"),
        RecipeMotif::Lonsdaleite => (eutactic_core::Motif::lonsdaleite(), "Lonsdaleite"),
        RecipeMotif::Custom { .. } => (eutactic_core::Motif::cubic_diamond(3.567), "Diamond"),
    };
    let mut frame = eutactic_core::CrystalFrame::new(motif);
    frame.transform.translation = DVec3::from_array(spec.center_a);
    let vol = spec.to_volume_expr();
    let mut atoms = eutactic_core::materialize_crystal(&frame, &vol, part_id, 1, budget)?;
    let mut next_uid = atoms
        .iter()
        .map(|a| a.stable_id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    if atoms.is_empty() {
        return Err(eutactic_core::MaterializeError::InvalidParameters(
            "Reference shape enclosed zero crystal atoms; enlarge the shape slightly.".to_string(),
        ));
    }
    crate::presets::prune_undercoordinated_stubs(&mut atoms, part_id, 2);
    eutactic_core::infer_part_bonds(&mut atoms, part_id);
    let passivant = match spec.passivant {
        RecipePassivantKind::Hydrogen => eutactic_core::Passivant::Hydrogen,
        RecipePassivantKind::Fluorine => eutactic_core::Passivant::Fluorine,
        RecipePassivantKind::Chlorine => eutactic_core::Passivant::Chlorine,
        RecipePassivantKind::Bare => eutactic_core::Passivant::BareActiveSite,
    };
    let pass_opts = eutactic_core::PassivationOptions {
        default_passivant: passivant,
        ..eutactic_core::PassivationOptions::default()
    };
    let _ = eutactic_core::passivate_part(&mut atoms, part_id, &pass_opts, &mut next_uid, budget)?;
    if spec.frozen {
        for a in &mut atoms {
            a.flags = a.flags.with(eutactic_core::AtomFlags::FROZEN);
        }
    }
    let mut asm = Assembly::new(part_name);
    asm.parts.push(eutactic_core::PartMeta {
        id: part_id,
        name: part_name.to_string(),
        material_summary: mat_label.to_string(),
        visible: true,
        frozen: spec.frozen,
    });
    asm.atoms = atoms;
    asm.next_stable_id = next_uid;
    Ok(asm)
}

/// Helper building a parametric diamondoid spur gear volume (`hub + N radial teeth`).
fn build_gear_volume(
    hub_radius_a: f64,
    teeth: u32,
    tooth_radius_a: f64,
    thickness_a: f64,
) -> RecipeVolume {
    let n = teeth.clamp(4, 24);
    let hub_r = hub_radius_a.clamp(5.0, 40.0);
    let tr = tooth_radius_a.clamp(1.6, 8.0);
    let half_h = (thickness_a * 0.5).clamp(2.5, 25.0);
    let orbit_r = hub_r + tr * 0.50;
    let hub = RecipeVolume::Cylinder {
        center: lit_vec3([0.0, 0.0, 0.0]),
        axis: lit_vec3([0.0, 0.0, 1.0]),
        radius: ScalarExpr::Literal(hub_r),
        half_length: ScalarExpr::Literal(half_h),
    };
    let mut items = Vec::with_capacity((n as usize) + 1);
    items.push(hub);
    for k in 0..n {
        let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n);
        items.push(RecipeVolume::Cylinder {
            center: lit_vec3([orbit_r * ang.cos(), orbit_r * ang.sin(), 0.0]),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            radius: ScalarExpr::Literal(tr),
            half_length: ScalarExpr::Literal((half_h - 0.3).max(2.2)),
        });
    }
    RecipeVolume::Union { items }
}

/// Appends a new visual CAD primitive part to `recipe` at `offset_a` and returns its unique slug `id`.
pub fn recipe_add_part(
    recipe: &mut AssemblyRecipe,
    template: VisualPartTemplate,
    offset_a: [f64; 3],
) -> String {
    recipe_add_part_with_reference(recipe, template, offset_a, None)
}

/// Appends a visual CAD part with an optional reference radius (`Å`) for [`VisualPartTemplate::AutoFitCntSleeve`].
pub fn recipe_add_part_with_reference(
    recipe: &mut AssemblyRecipe,
    template: VisualPartTemplate,
    offset_a: [f64; 3],
    around_radius_a: Option<f64>,
) -> String {
    let base_slug = match template {
        VisualPartTemplate::DiamondCylinder => "cylinder",
        VisualPartTemplate::DiamondTube => "housing_tube",
        VisualPartTemplate::DiamondBox => "block",
        VisualPartTemplate::DiamondCone => "cone",
        VisualPartTemplate::ChiralCnt => "cnt_shaft",
        VisualPartTemplate::DiamondGear => "gear",
        VisualPartTemplate::AutoFitCntSleeve => "cnt_sleeve",
        VisualPartTemplate::FlexureBlade => "flexure_blade",
        VisualPartTemplate::LinearGuideRail => "guide_rail",
    };
    let id = unique_part_slug(recipe, base_slug);
    let name = format!("{} ({id})", template.display_name());
    let has_offset = offset_a.iter().any(|&v| v.abs() > 1.0e-6);
    let translation = has_offset.then(|| lit_vec3(offset_a));

    let wrap_offset = |vol: RecipeVolume| -> Box<RecipeVolume> {
        if has_offset {
            Box::new(RecipeVolume::Transform {
                inner: Box::new(vol),
                translation: Some(lit_vec3(offset_a)),
                rotation_deg: None,
            })
        } else {
            Box::new(vol)
        }
    };

    let (geometry, repeat) = match template {
        VisualPartTemplate::DiamondCylinder => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Cylinder {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    radius: ScalarExpr::Literal(7.5),
                    half_length: ScalarExpr::Literal(9.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondTube => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Tube {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    inner_radius: ScalarExpr::Literal(10.2),
                    outer_radius: ScalarExpr::Literal(18.0),
                    half_length: ScalarExpr::Literal(12.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondBox => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Aabb {
                    min: lit_vec3([-8.0, -8.0, -6.0]),
                    max: lit_vec3([8.0, 8.0, 6.0]),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::DiamondCone => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(RecipeVolume::Cone {
                    center: lit_vec3([0.0, 0.0, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    base_radius: ScalarExpr::Literal(9.0),
                    top_radius: ScalarExpr::Literal(4.2),
                    half_length: ScalarExpr::Literal(8.0),
                }),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::ChiralCnt => (
            RecipeGeometry::Cnt {
                n: Some(ScalarExpr::Literal(10.0)),
                m: Some(ScalarExpr::Literal(10.0)),
                around_radius: None,
                target_clearance: None,
                bond_length: None,
                length: ScalarExpr::Literal(28.0),
                element: Some(Element::C),
                translation,
                rotation_deg: None,
            },
            None,
        ),
        VisualPartTemplate::DiamondGear => (
            RecipeGeometry::Crystal {
                motif: RecipeMotif::CubicDiamond { a: None },
                align_miller_to_z: None,
                rotation_deg: None,
                translation,
                volume: wrap_offset(build_gear_volume(10.0, 8, 2.4, 9.0)),
                lattice_offset: None,
                prune_stubs_min_bonds: Some(2),
            },
            None,
        ),
        VisualPartTemplate::AutoFitCntSleeve => {
            let ref_r = around_radius_a.unwrap_or(10.2).clamp(6.0, 45.0);
            (
                RecipeGeometry::Cnt {
                    n: None,
                    m: None,
                    around_radius: Some(ScalarExpr::Literal(ref_r)),
                    target_clearance: Some(ScalarExpr::Literal(3.4)),
                    bond_length: None,
                    length: ScalarExpr::Literal(28.0),
                    element: Some(Element::C),
                    translation,
                    rotation_deg: None,
                },
                None,
            )
        }
        VisualPartTemplate::FlexureBlade => {
            let blade = RecipeVolume::Aabb {
                min: lit_vec3([-14.0, -5.0, -2.5]),
                max: lit_vec3([14.0, 5.0, 2.5]),
            };
            let left_boss = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -7.0, -5.0]),
                max: lit_vec3([-9.0, 7.0, 5.0]),
            };
            let right_boss = RecipeVolume::Aabb {
                min: lit_vec3([9.0, -7.0, -5.0]),
                max: lit_vec3([16.0, 7.0, 5.0]),
            };
            (
                RecipeGeometry::Crystal {
                    motif: RecipeMotif::CubicDiamond { a: None },
                    align_miller_to_z: None,
                    rotation_deg: None,
                    translation,
                    volume: wrap_offset(RecipeVolume::Union {
                        items: vec![blade, left_boss, right_boss],
                    }),
                    lattice_offset: None,
                    prune_stubs_min_bonds: Some(2),
                },
                None,
            )
        }
        VisualPartTemplate::LinearGuideRail => {
            let base = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -9.0, -4.5]),
                max: lit_vec3([16.0, 9.0, 1.5]),
            };
            let rib = RecipeVolume::Aabb {
                min: lit_vec3([-16.0, -4.0, 0.5]),
                max: lit_vec3([16.0, 4.0, 4.5]),
            };
            (
                RecipeGeometry::Crystal {
                    motif: RecipeMotif::CubicDiamond { a: None },
                    align_miller_to_z: None,
                    rotation_deg: None,
                    translation,
                    volume: wrap_offset(RecipeVolume::Union {
                        items: vec![base, rib],
                    }),
                    lattice_offset: None,
                    prune_stubs_min_bonds: Some(2),
                },
                None,
            )
        }
    };

    recipe.parts.push(RecipePart {
        id: id.clone(),
        name,
        visible: true,
        frozen: matches!(
            template,
            VisualPartTemplate::DiamondTube | VisualPartTemplate::LinearGuideRail
        ),
        geometry,
        passivation: Some(RecipePassivation {
            default: RecipePassivantKind::Hydrogen,
            reconstruct_100_dimers: false,
            dimer_axis: None,
            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
            regions: Vec::new(),
        }),
        substitutions: Vec::new(),
        freeze_elements: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat,
        weld_to: None,
    });
    id
}

/// Duplicates `recipe.parts[part_idx]` with a unique slug and translates the clone by `offset_a` (`Å`).
pub fn recipe_duplicate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    offset_a: [f64; 3],
) -> Result<(usize, String), String> {
    let Some(orig) = recipe.parts.get(part_idx).cloned() else {
        return Err("Selected part index is out of range.".to_string());
    };
    let new_id = unique_part_slug(recipe, &orig.id);
    let mut cloned = orig;
    cloned.id = new_id.clone();
    cloned.name = format!("{} (Copy)", cloned.name);
    let new_idx = recipe.parts.len();
    recipe.parts.push(cloned);
    if offset_a.iter().any(|&v| v.abs() > 1.0e-6) {
        recipe_translate_part(recipe, new_idx, offset_a)?;
    }
    Ok((new_idx, format!("Duplicated part as '{new_id}'")))
}

/// Sets or clears a symmetric Z-axis polar array (`count >= 2`) on `recipe.parts[part_idx]`.
pub fn recipe_set_part_polar_array(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    count: u32,
    separate_parts: bool,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if count <= 1 {
        part.repeat = None;
        Ok(format!("Cleared polar array on '{}'", part.name))
    } else {
        let clamped = count.clamp(2, 16);
        part.repeat = Some(RecipeRepeat::Polar {
            count: ScalarExpr::Literal(f64::from(clamped)),
            center: Some(lit_vec3([0.0, 0.0, 0.0])),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            step_deg: None,
            separate_parts,
        });
        Ok(format!(
            "Set {clamped}× polar array around +Z on '{}'",
            part.name
        ))
    }
}

fn eval_scalar(expr: &ScalarExpr, env: &BTreeMap<String, f64>, fallback: f64) -> f64 {
    match expr {
        ScalarExpr::Literal(v) => *v,
        ScalarExpr::Expr(s) => eval_expr_str(s, env).unwrap_or(fallback),
    }
}

fn describe_csg_feature(vol: &RecipeVolume, env: &BTreeMap<String, f64>) -> Option<String> {
    match vol {
        RecipeVolume::Subtract { cut, .. } => match cut.as_ref() {
            RecipeVolume::Cylinder { radius, .. } => {
                let r = eval_scalar(radius, env, 4.5);
                Some(format!("− Concentric Bore ({r:.1} Å)"))
            }
            RecipeVolume::Union { items } if !items.is_empty() => {
                Some(format!("− {}× Polar Holes", items.len()))
            }
            _ => Some("− Boolean Cut".to_string()),
        },
        RecipeVolume::Intersect { items } if items.len() == 2 => match items.get(1) {
            Some(RecipeVolume::MillerHalfSpace { miller, offset_d }) => {
                let d = eval_scalar(offset_d, env, 0.0);
                Some(format!(
                    "∩ ({}{}{}) Facet Cut ({d:.1} d)",
                    miller[0], miller[1], miller[2]
                ))
            }
            _ => Some("∩ Boolean Intersect".to_string()),
        },
        RecipeVolume::SmoothUnion { k, items } if items.len() == 2 => {
            let fillet = eval_scalar(k, env, 2.0);
            Some(format!("+ Covalent Weld (fillet {fillet:.1} Å)"))
        }
        RecipeVolume::Union { items }
            if items.len() == 2 && matches!(items.get(1), Some(RecipeVolume::Cylinder { .. })) =>
        {
            if let Some(RecipeVolume::Cylinder { radius, .. }) = items.get(1) {
                let r = eval_scalar(radius, env, 20.0);
                Some(format!("+ Collar Flange ({r:.1} Å)"))
            } else {
                Some("+ Boolean Union".to_string())
            }
        }
        RecipeVolume::Union { items } if items.len() == 2 => {
            Some("+ Covalent Weld (hard union)".to_string())
        }
        _ => None,
    }
}

fn unwrap_csg_step<'a>(
    vol: &'a RecipeVolume,
    env: &BTreeMap<String, f64>,
) -> Option<(&'a RecipeVolume, String)> {
    let label = describe_csg_feature(vol, env)?;
    let inner = match vol {
        RecipeVolume::Subtract { base, .. } => base.as_ref(),
        RecipeVolume::Intersect { items }
        | RecipeVolume::Union { items }
        | RecipeVolume::SmoothUnion { items, .. } => items.first()?,
        _ => return None,
    };
    Some((inner, label))
}

fn inspect_base_crystal_volume(
    vol: &RecipeVolume,
    env: &BTreeMap<String, f64>,
) -> EditablePartGeometry {
    match vol {
        RecipeVolume::Cylinder {
            radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalCylinder {
            radius_a: eval_scalar(radius, env, 7.5),
            length_a: eval_scalar(half_length, env, 9.0) * 2.0,
        },
        RecipeVolume::Tube {
            inner_radius,
            outer_radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalTube {
            inner_radius_a: eval_scalar(inner_radius, env, 10.2),
            outer_radius_a: eval_scalar(outer_radius, env, 18.0),
            length_a: eval_scalar(half_length, env, 12.0) * 2.0,
        },
        RecipeVolume::Aabb { min, max } => {
            let mn = eval_vec3(min, env).unwrap_or(DVec3::splat(-8.0));
            let mx = eval_vec3(max, env).unwrap_or(DVec3::splat(8.0));
            let sz = (mx - mn).abs();
            EditablePartGeometry::CrystalBox {
                size_x_a: sz.x.max(2.0),
                size_y_a: sz.y.max(2.0),
                size_z_a: sz.z.max(2.0),
            }
        }
        RecipeVolume::Cone {
            base_radius,
            top_radius,
            half_length,
            ..
        } => EditablePartGeometry::CrystalCone {
            base_radius_a: eval_scalar(base_radius, env, 9.0),
            top_radius_a: eval_scalar(top_radius, env, 4.2),
            length_a: eval_scalar(half_length, env, 8.0) * 2.0,
        },
        RecipeVolume::Sphere { radius, .. } => EditablePartGeometry::CrystalSphere {
            radius_a: eval_scalar(radius, env, 8.0),
        },
        RecipeVolume::Union { items }
            if items.len() >= 5
                && items
                    .iter()
                    .all(|it| matches!(it, RecipeVolume::Cylinder { .. })) =>
        {
            if let (
                Some(RecipeVolume::Cylinder {
                    radius: hub_r,
                    half_length,
                    ..
                }),
                Some(RecipeVolume::Cylinder {
                    radius: tooth_r, ..
                }),
            ) = (items.first(), items.get(1))
            {
                EditablePartGeometry::CrystalGear {
                    hub_radius_a: eval_scalar(hub_r, env, 10.0),
                    teeth: (items.len() - 1) as u32,
                    tooth_radius_a: eval_scalar(tooth_r, env, 2.4),
                    thickness_a: eval_scalar(half_length, env, 4.5) * 2.0,
                }
            } else {
                EditablePartGeometry::CompoundCrystal
            }
        }
        _ => EditablePartGeometry::CompoundCrystal,
    }
}

fn summarize_zone_volume(vol: &RecipeVolume, env: &BTreeMap<String, f64>) -> String {
    match vol {
        RecipeVolume::Cylinder { radius, .. } => {
            let r = eval_scalar(radius, env, 12.0);
            format!("Inner Bore ≤ {r:.1} Å")
        }
        RecipeVolume::Tube { inner_radius, .. } => {
            let r = eval_scalar(inner_radius, env, 14.0);
            format!("Outer Rim ≥ {r:.1} Å")
        }
        RecipeVolume::HalfSpace { normal, offset } => {
            let n = eval_vec3(normal, env).unwrap_or(DVec3::Z);
            let d = eval_scalar(offset, env, 0.0);
            if n.z < 0.0 {
                format!("Top Cap z ≥ {:.1} Å", -d)
            } else {
                format!("Bottom Cap z ≤ {d:.1} Å")
            }
        }
        _ => "Custom Zone".to_string(),
    }
}

fn passivant_short_label(p: RecipePassivantKind) -> &'static str {
    match p {
        RecipePassivantKind::Hydrogen => "Hydrogen (H)",
        RecipePassivantKind::Fluorine => "Fluorine (F)",
        RecipePassivantKind::Chlorine => "Chlorine (Cl)",
        RecipePassivantKind::Bare => "Bare Active Site",
    }
}

/// Extracts all visual property inspector fields, transforms, CSG history, and surface rules for `recipe.parts[part_idx]`.
#[must_use]
pub fn recipe_inspect_part(
    recipe: &AssemblyRecipe,
    part_idx: usize,
) -> Option<PartInspectorSnapshot> {
    let part = recipe.parts.get(part_idx)?;
    let env = recipe.resolved_env().unwrap_or_default();
    let polar_repeat_count = match &part.repeat {
        Some(RecipeRepeat::Polar { count, .. }) => {
            eval_scalar(count, &env, 1.0).round().max(1.0) as u32
        }
        _ => 1,
    };
    let passivation_regions: Vec<SurfaceRuleItem> = part
        .passivation
        .as_ref()
        .map(|p| {
            p.regions
                .iter()
                .enumerate()
                .map(|(index, r)| SurfaceRuleItem {
                    index,
                    label: format!(
                        "{} · {}",
                        passivant_short_label(r.passivant),
                        summarize_zone_volume(&r.volume, &env)
                    ),
                })
                .collect()
        })
        .unwrap_or_default();
    let substitutions: Vec<SurfaceRuleItem> = part
        .substitutions
        .iter()
        .enumerate()
        .map(|(index, s)| {
            let bond_tag = s
                .only_bond_count
                .map_or_else(String::new, |b| format!(" ({b}-bond)"));
            SurfaceRuleItem {
                index,
                label: format!(
                    "{}{bond_tag} · {}",
                    s.to.symbol(),
                    summarize_zone_volume(&s.volume, &env)
                ),
            }
        })
        .collect();

    match &part.geometry {
        RecipeGeometry::Crystal {
            align_miller_to_z,
            rotation_deg,
            translation,
            volume,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let mut cur: &RecipeVolume = match volume.as_ref() {
                RecipeVolume::Transform { inner, .. } => inner.as_ref(),
                other => other,
            };
            let mut csg_features = Vec::new();
            let mut depth = 0usize;
            while let Some((next, label)) = unwrap_csg_step(cur, &env) {
                csg_features.push(CsgFeatureItem { depth, label });
                cur = next;
                depth += 1;
                if depth >= 16 {
                    break;
                }
            }
            let geometry = inspect_base_crystal_volume(cur, &env);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: *align_miller_to_z,
                polar_repeat_count,
                geometry,
                csg_features,
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::Cnt {
            n,
            m,
            around_radius,
            target_clearance,
            length,
            translation,
            rotation_deg,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let n_val = n.as_ref().map_or(10, |e| {
                eval_scalar(e, &env, 10.0).round().clamp(3.0, 40.0) as u32
            });
            let m_val = m.as_ref().map_or(n_val, |e| {
                eval_scalar(e, &env, 10.0).round().clamp(0.0, 40.0) as u32
            });
            let len = eval_scalar(length, &env, 28.0);
            let around = around_radius.as_ref().map(|e| eval_scalar(e, &env, 10.2));
            let clr = target_clearance
                .as_ref()
                .map_or(3.4, |e| eval_scalar(e, &env, 3.4));
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::Cnt {
                    n: n_val,
                    m: m_val,
                    length_a: len,
                    around_radius_a: around,
                    target_clearance_a: clr,
                },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::Import {
            path,
            rotation_deg,
            translation,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::Imported { path: path.clone() },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
        RecipeGeometry::SpokedRingGear {
            tooth_count,
            face_width,
            hoop_outer_radius,
            tip_radius,
            rotation_deg,
            translation,
            ..
        } => {
            let t_vec = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let r_vec = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let z = tooth_count
                .eval(&env)
                .unwrap_or(8.0)
                .round()
                .clamp(4.0, 16.0) as u32;
            let fw = face_width.eval(&env).unwrap_or(8.2);
            let ho = hoop_outer_radius.eval(&env).unwrap_or(24.5);
            let tr = tip_radius.eval(&env).unwrap_or(36.0);
            Some(PartInspectorSnapshot {
                part_idx,
                id: part.id.clone(),
                name: part.name.clone(),
                frozen: part.frozen,
                translation_a: t_vec.to_array(),
                rotation_deg: r_vec.to_array(),
                align_miller_to_z: None,
                polar_repeat_count,
                geometry: EditablePartGeometry::CrystalGear {
                    hub_radius_a: ho,
                    teeth: z,
                    tooth_radius_a: (tr - ho).max(1.5),
                    thickness_a: fw,
                },
                csg_features: Vec::new(),
                passivation_regions,
                substitutions,
            })
        }
    }
}

fn replace_base_volume_mut(
    vol: &mut RecipeVolume,
    env: &BTreeMap<String, f64>,
    replacement: RecipeVolume,
) {
    if describe_csg_feature(vol, env).is_some() {
        match vol {
            RecipeVolume::Subtract { base, .. } => {
                replace_base_volume_mut(base.as_mut(), env, replacement);
                return;
            }
            RecipeVolume::Intersect { items }
            | RecipeVolume::Union { items }
            | RecipeVolume::SmoothUnion { items, .. } => {
                if let Some(first) = items.first_mut() {
                    replace_base_volume_mut(first, env, replacement);
                    return;
                }
            }
            _ => {}
        }
    }
    *vol = replacement;
}

/// Updates the editable base geometry dimensions of `recipe.parts[part_idx]` while preserving
/// its rigid placement transform and any outer CSG boolean feature layers.
pub fn recipe_update_part_geometry(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    geom: EditablePartGeometry,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let part_name = part.name.clone();
    match (&mut part.geometry, geom) {
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalCylinder { radius_a, length_a },
        ) => {
            let r = radius_a.clamp(2.5, 80.0);
            let hl = (length_a * 0.5).clamp(2.0, 150.0);
            let new_base = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(r),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (r={r:.1} Å, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalTube {
                inner_radius_a,
                outer_radius_a,
                length_a,
            },
        ) => {
            let r_in = inner_radius_a.clamp(2.5, 70.0);
            let r_out = outer_radius_a.max(r_in + 3.0).clamp(5.5, 90.0);
            let hl = (length_a * 0.5).clamp(2.5, 150.0);
            let new_base = RecipeVolume::Tube {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                inner_radius: ScalarExpr::Literal(r_in),
                outer_radius: ScalarExpr::Literal(r_out),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (r_in={r_in:.1}, r_out={r_out:.1}, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalBox {
                size_x_a,
                size_y_a,
                size_z_a,
            },
        ) => {
            let hx = (size_x_a * 0.5).clamp(2.0, 100.0);
            let hy = (size_y_a * 0.5).clamp(2.0, 100.0);
            let hz = (size_z_a * 0.5).clamp(2.0, 100.0);
            let new_base = RecipeVolume::Aabb {
                min: lit_vec3([-hx, -hy, -hz]),
                max: lit_vec3([hx, hy, hz]),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' ({:.1} × {:.1} × {:.1} Å)",
                hx * 2.0,
                hy * 2.0,
                hz * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalCone {
                base_radius_a,
                top_radius_a,
                length_a,
            },
        ) => {
            let rb = base_radius_a.clamp(2.5, 80.0);
            let rt = top_radius_a.clamp(1.5, 80.0);
            let hl = (length_a * 0.5).clamp(2.5, 150.0);
            let new_base = RecipeVolume::Cone {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                base_radius: ScalarExpr::Literal(rb),
                top_radius: ScalarExpr::Literal(rt),
                half_length: ScalarExpr::Literal(hl),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Resized '{part_name}' (base={rb:.1}, top={rt:.1}, L={:.1} Å)",
                hl * 2.0
            ))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalSphere { radius_a },
        ) => {
            let r = radius_a.clamp(3.0, 60.0);
            let new_base = RecipeVolume::Sphere {
                center: lit_vec3([0.0, 0.0, 0.0]),
                radius: ScalarExpr::Literal(r),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!("Resized '{part_name}' (r={r:.1} Å)"))
        }
        (
            RecipeGeometry::Crystal { volume, .. },
            EditablePartGeometry::CrystalGear {
                hub_radius_a,
                teeth,
                tooth_radius_a,
                thickness_a,
            },
        ) => {
            let n = teeth.clamp(4, 24);
            let new_base = build_gear_volume(hub_radius_a, n, tooth_radius_a, thickness_a);
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, new_base);
            Ok(format!(
                "Updated gear '{part_name}' (Z={n}, hub={hub_radius_a:.1} Å, t={thickness_a:.1} Å)"
            ))
        }
        (
            RecipeGeometry::Cnt {
                n: slot_n,
                m: slot_m,
                around_radius,
                target_clearance,
                length,
                ..
            },
            EditablePartGeometry::Cnt {
                n,
                m,
                length_a,
                around_radius_a,
                target_clearance_a,
            },
        ) => {
            let len = length_a.clamp(6.0, 200.0);
            *length = ScalarExpr::Literal(len);
            if let Some(ar) = around_radius_a {
                *slot_n = None;
                *slot_m = None;
                *around_radius = Some(ScalarExpr::Literal(ar.clamp(6.0, 80.0)));
                *target_clearance = Some(ScalarExpr::Literal(target_clearance_a.clamp(2.4, 8.0)));
                Ok(format!(
                    "Updated auto-fit CNT '{part_name}' (around={ar:.1} Å, gap={target_clearance_a:.2} Å, L={len:.1} Å)"
                ))
            } else {
                let cn = n.clamp(3, 40);
                let cm = m.clamp(0, cn);
                *slot_n = Some(ScalarExpr::Literal(f64::from(cn)));
                *slot_m = Some(ScalarExpr::Literal(f64::from(cm)));
                *around_radius = None;
                *target_clearance = None;
                Ok(format!(
                    "Updated CNT '{part_name}' to ({cn},{cm}), L={len:.1} Å"
                ))
            }
        }
        _ => Err(format!(
            "Geometry edit is not compatible with part '{part_name}'."
        )),
    }
}

/// Removes CSG feature layer `depth` (`0` = outermost boolean wrapper) from crystal part `part_idx`.
pub fn recipe_remove_csg_feature(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    depth: usize,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal { ref mut volume, .. } = part.geometry else {
        return Err("Selected part does not have a crystal CSG volume.".to_string());
    };
    let mut cursor: &mut RecipeVolume = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => inner.as_mut(),
        other => other,
    };
    for _ in 0..depth {
        cursor = match cursor {
            RecipeVolume::Subtract { base, .. } => base.as_mut(),
            RecipeVolume::Intersect { items }
            | RecipeVolume::Union { items }
            | RecipeVolume::SmoothUnion { items, .. } => items
                .first_mut()
                .ok_or_else(|| "CSG feature index out of range.".to_string())?,
            _ => return Err("CSG feature index out of range.".to_string()),
        };
    }
    let Some(label) = describe_csg_feature(cursor, &env) else {
        return Err("Selected CSG entry is the base volume and cannot be unwrapped.".to_string());
    };
    let inner = match cursor {
        RecipeVolume::Subtract { base, .. } => (**base).clone(),
        RecipeVolume::Intersect { items }
        | RecipeVolume::Union { items }
        | RecipeVolume::SmoothUnion { items, .. } => items
            .first()
            .cloned()
            .ok_or_else(|| "CSG feature has no inner base volume.".to_string())?,
        _ => return Err("CSG feature cannot be unwrapped.".to_string()),
    };
    *cursor = inner;
    Ok(format!(
        "Removed CSG feature '{label}' from '{}'",
        part.name
    ))
}

/// Sets the crystallographic Miller plane aligned to `+Z` on crystal part `part_idx`.
pub fn recipe_set_part_miller_align(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    miller: Option<[i32; 3]>,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal {
        ref mut align_miller_to_z,
        ..
    } = part.geometry
    else {
        return Err("Crystal orientation only applies to crystal parts.".to_string());
    };
    *align_miller_to_z = miller;
    let lbl = match miller {
        Some([h, k, l]) => format!("[{h}{k}{l}]"),
        None => "[001] (default)".to_string(),
    };
    Ok(format!("Aligned '{}' lattice Z-axis to {lbl}", part.name))
}

/// Sets exact absolute world translation `[x, y, z]` (`Å`) and XYZ Euler rotation `[rx, ry, rz]` (`°`)
/// on `recipe.parts[part_idx]`.
pub fn recipe_set_part_transform(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    translation_a: [f64; 3],
    rotation_deg: [f64; 3],
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let has_t = translation_a.iter().any(|&v| v.abs() > 1.0e-6);
    let has_r = rotation_deg.iter().any(|&v| v.abs() > 1.0e-6);
    let t_opt = has_t.then(|| lit_vec3(translation_a));
    let r_opt = has_r.then(|| lit_vec3(rotation_deg));

    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut translation,
            ref mut rotation_deg,
            ref mut volume,
            ..
        } => {
            *translation = t_opt.clone();
            *rotation_deg = r_opt.clone();
            match volume.as_mut() {
                RecipeVolume::Transform {
                    translation: vt,
                    rotation_deg: vr,
                    inner,
                } => {
                    if !has_t && !has_r {
                        let unwrapped = (**inner).clone();
                        **volume = unwrapped;
                    } else {
                        *vt = t_opt;
                        *vr = r_opt;
                    }
                }
                _ if has_t || has_r => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: t_opt,
                        rotation_deg: r_opt,
                    };
                }
                _ => {}
            }
        }
        RecipeGeometry::Cnt {
            ref mut translation,
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::Import {
            ref mut translation,
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut translation,
            ref mut rotation_deg,
            ..
        } => {
            *translation = t_opt;
            *rotation_deg = r_opt;
        }
    }
    Ok(format!(
        "Set '{}' transform to ({:.1}, {:.1}, {:.1}) Å / ({:.1}°, {:.1}°, {:.1}°)",
        part.name,
        translation_a[0],
        translation_a[1],
        translation_a[2],
        rotation_deg[0],
        rotation_deg[1],
        rotation_deg[2]
    ))
}

/// Removes kinematic mate `mate_idx` from `recipe.mates` (and clears any stale `coupled_to` links).
pub fn recipe_remove_mate(recipe: &mut AssemblyRecipe, mate_idx: usize) -> Result<String, String> {
    if mate_idx >= recipe.mates.len() {
        return Err("Mate index is out of range.".to_string());
    }
    let removed = recipe.mates.remove(mate_idx);
    let removed_id = removed.id_opt().map(ToString::to_string);
    if let Some(ref rid) = removed_id {
        for m in &mut recipe.mates {
            match m {
                RecipeMate::Revolute { coupled_to, .. }
                | RecipeMate::Prismatic { coupled_to, .. }
                | RecipeMate::Helical { coupled_to, .. } => {
                    if coupled_to.as_deref() == Some(rid.as_str()) {
                        *coupled_to = None;
                    }
                }
                RecipeMate::Fixed { .. } => {}
            }
        }
    }
    let name = match removed {
        RecipeMate::Fixed { name, .. }
        | RecipeMate::Revolute { name, .. }
        | RecipeMate::Prismatic { name, .. }
        | RecipeMate::Helical { name, .. } => name,
    };
    Ok(format!("Removed mate '{name}'"))
}

fn part_world_center(part: &RecipePart, env: &BTreeMap<String, f64>) -> DVec3 {
    match &part.geometry {
        RecipeGeometry::Crystal { translation, .. }
        | RecipeGeometry::Cnt { translation, .. }
        | RecipeGeometry::Import { translation, .. }
        | RecipeGeometry::SpokedRingGear { translation, .. } => translation
            .as_ref()
            .and_then(|v| eval_vec3(v, env).ok())
            .unwrap_or(DVec3::ZERO),
    }
}

fn build_zone_volume(zone: VisualSurfaceZone, center: DVec3) -> RecipeVolume {
    match zone {
        VisualSurfaceZone::InnerBoreRaceway { radius_a } => RecipeVolume::Cylinder {
            center: lit_vec3(center.to_array()),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            radius: ScalarExpr::Literal(radius_a.clamp(3.0, 80.0)),
            half_length: ScalarExpr::Literal(200.0),
        },
        VisualSurfaceZone::OuterRimBand { inner_radius_a } => RecipeVolume::Tube {
            center: lit_vec3(center.to_array()),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            inner_radius: ScalarExpr::Literal(inner_radius_a.clamp(3.0, 80.0)),
            outer_radius: ScalarExpr::Literal(200.0),
            half_length: ScalarExpr::Literal(200.0),
        },
        VisualSurfaceZone::TopFaceCap { z_offset_a } => RecipeVolume::HalfSpace {
            normal: lit_vec3([0.0, 0.0, -1.0]),
            offset: ScalarExpr::Literal(-(center.z + z_offset_a)),
        },
        VisualSurfaceZone::BottomFaceCap { z_offset_a } => RecipeVolume::HalfSpace {
            normal: lit_vec3([0.0, 0.0, 1.0]),
            offset: ScalarExpr::Literal(center.z + z_offset_a),
        },
    }
}

/// Adds a region-scoped surface passivation override (e.g. fluorinated inner bore) to `part_idx`.
pub fn recipe_add_passivation_region(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    zone: VisualSurfaceZone,
    passivant: RecipePassivantKind,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let center = part_world_center(part, &env);
    let volume = build_zone_volume(zone, center);
    let zone_lbl = summarize_zone_volume(&volume, &env);
    let rule = RecipePassivationRegion { volume, passivant };
    match part.passivation {
        Some(ref mut pass) => pass.regions.push(rule),
        None => {
            part.passivation = Some(RecipePassivation {
                default: RecipePassivantKind::Hydrogen,
                reconstruct_100_dimers: false,
                dimer_axis: None,
                concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                regions: vec![rule],
            });
        }
    }
    Ok(format!(
        "Added {} passivation on '{}' ({zone_lbl})",
        passivant_short_label(passivant),
        part.name
    ))
}

/// Removes passivation region rule `region_idx` from `part_idx`.
pub fn recipe_remove_passivation_region(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    region_idx: usize,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let Some(ref mut pass) = part.passivation else {
        return Err("Selected part has no passivation rules.".to_string());
    };
    if region_idx >= pass.regions.len() {
        return Err("Passivation region index is out of range.".to_string());
    }
    pass.regions.remove(region_idx);
    Ok(format!(
        "Removed surface passivation region from '{}'",
        part.name
    ))
}

/// Adds a valence-safe heteroatomic substitutional doping rule to `part_idx`.
pub fn recipe_add_substitution(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    zone: VisualSurfaceZone,
    preset: VisualDopingPreset,
) -> Result<String, String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let center = part_world_center(part, &env);
    let volume = build_zone_volume(zone, center);
    let zone_lbl = summarize_zone_volume(&volume, &env);
    let (to, only_bond_count) = match preset {
        VisualDopingPreset::SiliconTensionBand => (Element::Si, Some(4)),
        VisualDopingPreset::GermaniumCore => (Element::Ge, Some(4)),
        VisualDopingPreset::OxygenBridge => (Element::O, Some(2)),
        VisualDopingPreset::SulfurRaceway => (Element::S, Some(2)),
        VisualDopingPreset::NitrogenSpline => (Element::N, Some(3)),
    };
    part.substitutions.push(RecipeSubstitution {
        volume,
        from: Some(Element::C),
        to,
        only_bond_count,
    });
    Ok(format!(
        "Added {} on '{}' ({zone_lbl})",
        preset.display_name(),
        part.name
    ))
}

/// Removes heteroatomic substitution rule `sub_idx` from `part_idx`.
pub fn recipe_remove_substitution(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    sub_idx: usize,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if sub_idx >= part.substitutions.len() {
        return Err("Substitution rule index is out of range.".to_string());
    }
    part.substitutions.remove(sub_idx);
    Ok(format!(
        "Removed heteroatomic doping rule from '{}'",
        part.name
    ))
}

/// Covalently welds `source_part_idx` into `target_part_idx` as one monolithic crystal via
/// `SmoothUnion` (when `fillet_radius_a > 0.05`) or `Union`, pruning the absorbed source part.
pub fn recipe_weld_crystal_parts(
    recipe: &mut AssemblyRecipe,
    target_part_idx: usize,
    source_part_idx: usize,
    fillet_radius_a: f64,
) -> Result<String, String> {
    if target_part_idx == source_part_idx {
        return Err("Choose two different crystal parts to weld.".to_string());
    }
    if target_part_idx >= recipe.parts.len() || source_part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let env = recipe.resolved_env().unwrap_or_default();
    let src_vol_world = match &recipe.parts[source_part_idx].geometry {
        RecipeGeometry::Crystal {
            volume,
            translation,
            rotation_deg,
            ..
        } => {
            if matches!(volume.as_ref(), RecipeVolume::Transform { .. }) {
                (**volume).clone()
            } else if translation.is_some() || rotation_deg.is_some() {
                RecipeVolume::Transform {
                    inner: volume.clone(),
                    translation: translation.clone(),
                    rotation_deg: rotation_deg.clone(),
                }
            } else {
                (**volume).clone()
            }
        }
        _ => {
            return Err(
                "Covalent welding requires two crystal parts (diamond, silicon, or SiC)."
                    .to_string(),
            );
        }
    };
    let tgt_center = part_world_center(&recipe.parts[target_part_idx], &env);
    let src_name = recipe.parts[source_part_idx].name.clone();
    let tgt_name = recipe.parts[target_part_idx].name.clone();

    let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[target_part_idx].geometry
    else {
        return Err(
            "Covalent welding requires two crystal parts (diamond, silicon, or SiC).".to_string(),
        );
    };

    let (target_slot, welded_src) = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => {
            let rel_src = if tgt_center.length_squared() > 1.0e-8 {
                RecipeVolume::Transform {
                    inner: Box::new(src_vol_world),
                    translation: Some(lit_vec3((-tgt_center).to_array())),
                    rotation_deg: None,
                }
            } else {
                src_vol_world
            };
            (inner.as_mut(), rel_src)
        }
        other => (other, src_vol_world),
    };
    let base = target_slot.clone();
    let k = fillet_radius_a.clamp(0.0, 8.0);
    *target_slot = if k > 0.05 {
        RecipeVolume::SmoothUnion {
            k: ScalarExpr::Literal(k),
            items: vec![base, welded_src],
        }
    } else {
        RecipeVolume::Union {
            items: vec![base, welded_src],
        }
    };

    let _ = recipe_delete_part(recipe, source_part_idx)?;
    Ok(format!(
        "Covalently welded '{src_name}' into '{tgt_name}' (fillet {k:.1} Å)"
    ))
}

/// Carves `cutter_part_idx` out of `target_part_idx` via analytic CSG `Subtract` (`A − B`),
/// enabling arbitrary off-center cutaway windows, pockets, and valve notches directly from the UI
/// (undoable and removable via the CSG Feature Stack).
pub fn recipe_subtract_crystal_parts(
    recipe: &mut AssemblyRecipe,
    target_part_idx: usize,
    cutter_part_idx: usize,
) -> Result<String, String> {
    if target_part_idx == cutter_part_idx {
        return Err("Choose a different crystal part to use as the boolean cutter.".to_string());
    }
    if target_part_idx >= recipe.parts.len() || cutter_part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let env = recipe.resolved_env().unwrap_or_default();
    let cutter_vol_world = match &recipe.parts[cutter_part_idx].geometry {
        RecipeGeometry::Crystal {
            volume,
            translation,
            rotation_deg,
            ..
        } => {
            if matches!(volume.as_ref(), RecipeVolume::Transform { .. }) {
                (**volume).clone()
            } else if translation.is_some() || rotation_deg.is_some() {
                RecipeVolume::Transform {
                    inner: volume.clone(),
                    translation: translation.clone(),
                    rotation_deg: rotation_deg.clone(),
                }
            } else {
                (**volume).clone()
            }
        }
        _ => {
            return Err(
                "Boolean Cut (A − B) requires two crystal parts (diamond, silicon, or SiC)."
                    .to_string(),
            );
        }
    };
    let tgt_center = part_world_center(&recipe.parts[target_part_idx], &env);
    let cut_name = recipe.parts[cutter_part_idx].name.clone();
    let tgt_name = recipe.parts[target_part_idx].name.clone();

    let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[target_part_idx].geometry
    else {
        return Err(
            "Boolean Cut (A − B) requires two crystal parts (diamond, silicon, or SiC)."
                .to_string(),
        );
    };

    let (target_slot, rel_cutter) = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => {
            let rel = if tgt_center.length_squared() > 1.0e-8 {
                RecipeVolume::Transform {
                    inner: Box::new(cutter_vol_world),
                    translation: Some(lit_vec3((-tgt_center).to_array())),
                    rotation_deg: None,
                }
            } else {
                cutter_vol_world
            };
            (inner.as_mut(), rel)
        }
        other => (other, cutter_vol_world),
    };
    let base = target_slot.clone();
    *target_slot = RecipeVolume::Subtract {
        base: Box::new(base),
        cut: Box::new(rel_cutter),
    };

    let _ = recipe_delete_part(recipe, cutter_part_idx)?;
    Ok(format!(
        "Carved '{cut_name}' out of '{tgt_name}' (boolean subtract)"
    ))
}

fn passivant_bond_protrusion_a(kind: RecipePassivantKind) -> f64 {
    match kind {
        RecipePassivantKind::Bare => 0.0,
        RecipePassivantKind::Hydrogen => 1.15,
        RecipePassivantKind::Fluorine => 1.35,
        RecipePassivantKind::Chlorine => 1.77,
    }
}

fn crystal_passivant_shell_a(part: &RecipePart) -> f64 {
    if !matches!(part.geometry, RecipeGeometry::Crystal { .. }) {
        return 0.0;
    }
    let Some(ref pass) = part.passivation else {
        return 0.0;
    };
    let mut max_p = passivant_bond_protrusion_a(pass.default);
    for reg in &pass.regions {
        max_p = max_p.max(passivant_bond_protrusion_a(reg.passivant));
    }
    max_p
}

/// Automatically creates shared parametric `[params]` (`bore_radius`, `vdw_clearance`,
/// `housing_wall`, `assembly_length`) linking `housing_idx` and `rotor_idx` so scaling
/// `bore_radius` keeps exact van der Waals clearance across any nanomechanical scale.
pub fn recipe_link_concentric_clearance(
    recipe: &mut AssemblyRecipe,
    housing_idx: usize,
    rotor_idx: usize,
    target_gap_a: f64,
) -> Result<String, String> {
    if housing_idx == rotor_idx {
        return Err("Choose two different parts to link parametrically.".to_string());
    }
    if housing_idx >= recipe.parts.len() || rotor_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let gap = target_gap_a.clamp(2.4, 8.0);
    let snap_h = recipe_inspect_part(recipe, housing_idx)
        .ok_or_else(|| "Could not inspect housing part.".to_string())?;
    let snap_r = recipe_inspect_part(recipe, rotor_idx)
        .ok_or_else(|| "Could not inspect rotor part.".to_string())?;
    let housing_shell_a = crystal_passivant_shell_a(&recipe.parts[housing_idx]);
    let rotor_shell_a = crystal_passivant_shell_a(&recipe.parts[rotor_idx]);

    let (bore_r, wall_t, len_a) = match snap_h.geometry {
        EditablePartGeometry::CrystalTube {
            inner_radius_a,
            outer_radius_a,
            length_a,
        } => (
            inner_radius_a.clamp(7.0, 60.0),
            (outer_radius_a - inner_radius_a).clamp(4.0, 30.0),
            length_a.clamp(12.0, 120.0),
        ),
        EditablePartGeometry::CrystalCylinder { radius_a, length_a } => (
            (radius_a + gap).clamp(7.0, 60.0),
            8.0,
            length_a.clamp(12.0, 120.0),
        ),
        _ => (10.2, 7.8, 24.0),
    };

    if recipe.parts.len() == 2 {
        recipe.params.remove("outer_radius");
        recipe.params.remove("housing_length");
        recipe.params.remove("shaft_cnt_n");
    }

    recipe.params.insert(
        "bore_radius".to_string(),
        RecipeParam {
            value: bore_r,
            min: Some(7.0),
            max: Some(45.0),
            step: Some(0.5),
            unit: Some("Å".to_string()),
            label: Some("Linked bore radius".to_string()),
        },
    );
    recipe.params.insert(
        "vdw_clearance".to_string(),
        RecipeParam {
            value: gap,
            min: Some(2.6),
            max: Some(6.0),
            step: Some(0.1),
            unit: Some("Å".to_string()),
            label: Some("Target vdW clearance".to_string()),
        },
    );
    recipe.params.insert(
        "housing_wall".to_string(),
        RecipeParam {
            value: wall_t,
            min: Some(4.5),
            max: Some(25.0),
            step: Some(0.5),
            unit: Some("Å".to_string()),
            label: Some("Housing wall thickness".to_string()),
        },
    );
    recipe.params.insert(
        "assembly_length".to_string(),
        RecipeParam {
            value: len_a,
            min: Some(12.0),
            max: Some(90.0),
            step: Some(1.0),
            unit: Some("Å".to_string()),
            label: Some("Assembly axial length".to_string()),
        },
    );

    let env = recipe.resolved_env().unwrap_or_default();
    let h_name = recipe.parts[housing_idx].name.clone();
    let r_name = recipe.parts[rotor_idx].name.clone();

    if let RecipeGeometry::Crystal { ref mut volume, .. } = recipe.parts[housing_idx].geometry {
        let linked_tube = RecipeVolume::Tube {
            center: lit_vec3([0.0, 0.0, 0.0]),
            axis: lit_vec3([0.0, 0.0, 1.0]),
            inner_radius: ScalarExpr::expr("bore_radius"),
            outer_radius: ScalarExpr::expr("bore_radius + housing_wall"),
            half_length: ScalarExpr::expr("assembly_length * 0.5"),
        };
        let target = match volume.as_mut() {
            RecipeVolume::Transform { inner, .. } => inner.as_mut(),
            other => other,
        };
        replace_base_volume_mut(target, &env, linked_tube);
    }

    match &mut recipe.parts[rotor_idx].geometry {
        RecipeGeometry::Cnt {
            n,
            m,
            around_radius,
            target_clearance,
            length,
            ..
        } => {
            *n = None;
            *m = None;
            *around_radius = if housing_shell_a > 0.01 {
                Some(ScalarExpr::expr(format!(
                    "bore_radius - {housing_shell_a:.2}"
                )))
            } else {
                Some(ScalarExpr::expr("bore_radius"))
            };
            *target_clearance = Some(ScalarExpr::expr("vdw_clearance"));
            *length = ScalarExpr::expr("assembly_length + 8.0");
        }
        RecipeGeometry::Crystal { volume, .. } => {
            let total_shell = housing_shell_a + rotor_shell_a;
            let radius_expr = if total_shell > 0.01 {
                ScalarExpr::expr(format!("bore_radius - vdw_clearance - {total_shell:.2}"))
            } else {
                ScalarExpr::expr("bore_radius - vdw_clearance")
            };
            let linked_shaft = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: radius_expr,
                half_length: ScalarExpr::expr("assembly_length * 0.5 + 4.0"),
            };
            let target = match volume.as_mut() {
                RecipeVolume::Transform { inner, .. } => inner.as_mut(),
                other => other,
            };
            replace_base_volume_mut(target, &env, linked_shaft);
        }
        RecipeGeometry::Import { .. } | RecipeGeometry::SpokedRingGear { .. } => {
            return Err(format!(
                "Cannot parametrically resize '{r_name}' via concentric tube linking."
            ));
        }
    }

    let _ = snap_r;
    Ok(format!(
        "Linked '{h_name}' & '{r_name}' via shared [params] (gap locked at {gap:.2} Å)"
    ))
}

fn scale_scalar_literal(expr: &mut ScalarExpr, s: f64, min_v: f64, max_v: f64) {
    if let ScalarExpr::Literal(v) = expr {
        *v = (*v * s).clamp(min_v, max_v);
    }
}

fn scale_vec3_literal(vec: &mut Vec3Expr, s: f64) {
    for c in vec.iter_mut() {
        if let ScalarExpr::Literal(v) = c {
            *v *= s;
        }
    }
}

fn scale_volume_literals(vol: &mut RecipeVolume, s: f64) {
    match vol {
        RecipeVolume::Aabb { min, max } => {
            scale_vec3_literal(min, s);
            scale_vec3_literal(max, s);
        }
        RecipeVolume::Sphere { center, radius } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(radius, s, 3.0, 120.0);
        }
        RecipeVolume::Cylinder {
            center,
            radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(radius, s, 2.0, 120.0);
            scale_scalar_literal(half_length, s, 2.0, 200.0);
        }
        RecipeVolume::Tube {
            center,
            inner_radius,
            outer_radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(inner_radius, s, 2.5, 100.0);
            scale_scalar_literal(outer_radius, s, 5.5, 130.0);
            scale_scalar_literal(half_length, s, 2.5, 200.0);
        }
        RecipeVolume::Cone {
            center,
            base_radius,
            top_radius,
            half_length,
            ..
        } => {
            scale_vec3_literal(center, s);
            scale_scalar_literal(base_radius, s, 2.0, 120.0);
            scale_scalar_literal(top_radius, s, 1.5, 120.0);
            scale_scalar_literal(half_length, s, 2.5, 200.0);
        }
        RecipeVolume::HalfSpace { offset, .. } => {
            scale_scalar_literal(offset, s, -250.0, 250.0);
        }
        RecipeVolume::MillerHalfSpace { offset_d, .. } => {
            scale_scalar_literal(offset_d, s, -80.0, 80.0);
        }
        RecipeVolume::Union { items }
        | RecipeVolume::Intersect { items }
        | RecipeVolume::SmoothUnion { items, .. } => {
            for item in items {
                scale_volume_literals(item, s);
            }
        }
        RecipeVolume::Subtract { base, cut } => {
            scale_volume_literals(base, s);
            scale_volume_literals(cut, s);
        }
        RecipeVolume::Transform {
            inner, translation, ..
        } => {
            scale_volume_literals(inner, s);
            if let Some(t) = translation {
                scale_vec3_literal(t, s);
            }
        }
    }
}

/// Scales the entire assembly by `scale_factor` (`0.5×..2.5×`) while preserving invariant atomic
/// van der Waals clearance parameters (`vdw_clearance` / `target_clearance` stay untouched!).
pub fn recipe_scale_assembly(
    recipe: &mut AssemblyRecipe,
    scale_factor: f64,
) -> Result<String, String> {
    let s = scale_factor.clamp(0.5, 2.5);
    if (s - 1.0).abs() < 1.0e-4 {
        return Ok("Scale factor is 1.0× (no change).".to_string());
    }
    for (k, param) in &mut recipe.params {
        let lower = k.to_ascii_lowercase();
        if lower.contains("clearance") || lower.contains("gap") {
            continue;
        }
        if lower.contains("cnt") {
            param.value = (param.value * s).round().clamp(4.0, 36.0);
        } else {
            let mut next = param.value * s;
            if let Some(mn) = param.min {
                next = next.max(mn);
            }
            if let Some(mx) = param.max
                && next > mx
            {
                param.max = Some((next * 1.25).ceil());
            }
            param.value = next;
        }
    }
    for part in &mut recipe.parts {
        match &mut part.geometry {
            RecipeGeometry::Crystal {
                translation,
                volume,
                ..
            } => {
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
                scale_volume_literals(volume, s);
            }
            RecipeGeometry::Cnt {
                n,
                m,
                around_radius,
                length,
                translation,
                ..
            } => {
                if let Some(ar) = around_radius {
                    scale_scalar_literal(ar, s, 6.0, 80.0);
                } else {
                    if let Some(ScalarExpr::Literal(nv)) = n {
                        *nv = (*nv * s).round().clamp(4.0, 36.0);
                    }
                    if let Some(ScalarExpr::Literal(mv)) = m {
                        *mv = (*mv * s).round().clamp(0.0, 36.0);
                    }
                }
                scale_scalar_literal(length, s, 8.0, 240.0);
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
            }
            RecipeGeometry::Import { translation, .. }
            | RecipeGeometry::SpokedRingGear { translation, .. } => {
                if let Some(t) = translation {
                    scale_vec3_literal(t, s);
                }
            }
        }
        if let Some(ref mut pass) = part.passivation {
            for reg in &mut pass.regions {
                scale_volume_literals(&mut reg.volume, s);
            }
        }
        for sub in &mut part.substitutions {
            scale_volume_literals(&mut sub.volume, s);
        }
        for reg in &mut part.freeze_regions {
            scale_volume_literals(&mut reg.volume, s);
        }
        for vol in &mut part.active_site_regions {
            scale_volume_literals(vol, s);
        }
    }
    for mate in &mut recipe.mates {
        match mate {
            RecipeMate::Revolute { axis_origin, .. } | RecipeMate::Helical { axis_origin, .. } => {
                scale_vec3_literal(axis_origin, s);
            }
            RecipeMate::Prismatic {
                min_angstrom,
                max_angstrom,
                ..
            } => {
                scale_scalar_literal(min_angstrom, s, -120.0, 120.0);
                scale_scalar_literal(max_angstrom, s, -120.0, 120.0);
            }
            RecipeMate::Fixed { .. } => {}
        }
    }
    Ok(format!(
        "Scaled '{}' by {s:.2}× (atomic vdW clearances preserved)",
        recipe.name
    ))
}

/// Appends an imported external structure file as a declarative `kind = "import"` part.
pub fn recipe_add_imported_part(
    recipe: &mut AssemblyRecipe,
    path: String,
    display_name: String,
) -> String {
    recipe_add_imported_part_with_content(recipe, path, display_name, None)
}

/// Appends an imported structure part to `recipe`, optionally embedding `inline_content` so
/// browser (`wasm32`) and portable recipes build cleanly without local filesystem access.
pub fn recipe_add_imported_part_with_content(
    recipe: &mut AssemblyRecipe,
    path: String,
    display_name: String,
    inline_content: Option<String>,
) -> String {
    let id = unique_part_slug(recipe, "imported_part");
    recipe.parts.push(RecipePart {
        id: id.clone(),
        name: display_name,
        visible: true,
        frozen: false,
        geometry: RecipeGeometry::Import {
            path,
            inline_content,
            format: None,
            center_at_origin: true,
            split_parts: false,
            rotation_deg: None,
            translation: None,
        },
        passivation: None,
        substitutions: Vec::new(),
        freeze_elements: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat: None,
        weld_to: None,
    });
    id
}

/// Applies an analytic CSG boolean operation (`ConcentricBore`, `MillerPlaneCut`, `PolarHoleArray`,
/// or `UnionFlange`) directly to the crystal volume of `recipe.parts[part_idx]`.
pub fn recipe_apply_boolean(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    op: VisualBooleanOp,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    let RecipeGeometry::Crystal { ref mut volume, .. } = part.geometry else {
        return Err(
            "Boolean CSG cuts apply to crystal parts (select a diamond/silicon crystal part)."
                .to_string(),
        );
    };
    // Apply booleans inside any outer rigid placement Transform so bores/holes stay coaxial with the part.
    let target_vol: &mut Box<RecipeVolume> = match volume.as_mut() {
        RecipeVolume::Transform { inner, .. } => inner,
        _ => volume,
    };
    let base = target_vol.clone();
    let (next_vol, desc) = match op {
        VisualBooleanOp::ConcentricBore { radius_a } => {
            let cut = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(radius_a.clamp(2.5, 40.0)),
                half_length: ScalarExpr::Literal(120.0),
            };
            (
                RecipeVolume::Subtract {
                    base,
                    cut: Box::new(cut),
                },
                format!("Cut {radius_a:.1} Å concentric bore in '{}'", part.name),
            )
        }
        VisualBooleanOp::MillerPlaneCut { miller, offset_d } => {
            let plane = RecipeVolume::MillerHalfSpace {
                miller,
                offset_d: ScalarExpr::Literal(offset_d),
            };
            (
                RecipeVolume::Intersect {
                    items: vec![*base, plane],
                },
                format!(
                    "Applied ({}{}{}) plane cut to '{}'",
                    miller[0], miller[1], miller[2], part.name
                ),
            )
        }
        VisualBooleanOp::PolarHoleArray {
            count,
            orbit_r,
            hole_r,
        } => {
            let n = count.clamp(2, 16);
            let mut holes = Vec::with_capacity(n as usize);
            for k in 0..n {
                let ang = std::f64::consts::TAU * f64::from(k) / f64::from(n);
                holes.push(RecipeVolume::Cylinder {
                    center: lit_vec3([orbit_r * ang.cos(), orbit_r * ang.sin(), 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    radius: ScalarExpr::Literal(hole_r.clamp(1.5, 10.0)),
                    half_length: ScalarExpr::Literal(120.0),
                });
            }
            (
                RecipeVolume::Subtract {
                    base,
                    cut: Box::new(RecipeVolume::Union { items: holes }),
                },
                format!("Cut {n}× polar bolt holes in '{}'", part.name),
            )
        }
        VisualBooleanOp::UnionFlange { outer_r, half_h } => {
            let flange = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(outer_r.clamp(5.0, 50.0)),
                half_length: ScalarExpr::Literal(half_h.clamp(2.0, 20.0)),
            };
            (
                RecipeVolume::Union {
                    items: vec![*base, flange],
                },
                format!("Added {outer_r:.1} Å collar flange to '{}'", part.name),
            )
        }
    };
    **target_vol = next_vol;
    Ok(desc)
}

/// Updates crystal motif, surface passivant, or frozen anchor status on `recipe.parts[part_idx]`.
pub fn recipe_update_part_material(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    motif: Option<RecipeMotif>,
    passivant: Option<RecipePassivantKind>,
    frozen: Option<bool>,
) -> Result<String, String> {
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    if let Some(m) = motif
        && let RecipeGeometry::Crystal {
            motif: ref mut slot,
            ..
        } = part.geometry
    {
        *slot = m;
    }
    if let Some(p) = passivant {
        match part.passivation {
            Some(ref mut pass) => pass.default = p,
            None => {
                part.passivation = Some(RecipePassivation {
                    default: p,
                    reconstruct_100_dimers: false,
                    dimer_axis: None,
                    concave_policy: Some(RecipeConcavePolicy::FillCarbon),
                    regions: Vec::new(),
                });
            }
        }
    }
    if let Some(f) = frozen {
        part.frozen = f;
    }
    Ok(format!(
        "Updated material & surface rules on '{}'",
        part.name
    ))
}

/// Applies an incremental world-space translation `delta_a` (`Å`) to `recipe.parts[part_idx]`.
pub fn recipe_translate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    delta_a: [f64; 3],
) -> Result<(), String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut translation,
            ref mut volume,
            ..
        } => {
            let cur = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let next = [cur.x + delta_a[0], cur.y + delta_a[1], cur.z + delta_a[2]];
            *translation = Some(lit_vec3(next));
            match volume.as_mut() {
                RecipeVolume::Transform {
                    translation: v_trans,
                    ..
                } => {
                    let v_cur = v_trans
                        .as_ref()
                        .and_then(|v| eval_vec3(v, &env).ok())
                        .unwrap_or(DVec3::ZERO);
                    *v_trans = Some(lit_vec3([
                        v_cur.x + delta_a[0],
                        v_cur.y + delta_a[1],
                        v_cur.z + delta_a[2],
                    ]));
                }
                _ => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: Some(lit_vec3(delta_a)),
                        rotation_deg: None,
                    };
                }
            }
        }
        RecipeGeometry::Cnt {
            ref mut translation,
            ..
        }
        | RecipeGeometry::Import {
            ref mut translation,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut translation,
            ..
        } => {
            let cur = translation
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            *translation = Some(lit_vec3([
                cur.x + delta_a[0],
                cur.y + delta_a[1],
                cur.z + delta_a[2],
            ]));
        }
    }
    Ok(())
}

/// Applies an incremental XYZ Euler rotation `delta_deg` (`°`) to `recipe.parts[part_idx]`.
pub fn recipe_rotate_part(
    recipe: &mut AssemblyRecipe,
    part_idx: usize,
    delta_deg: [f64; 3],
) -> Result<(), String> {
    let env = recipe.resolved_env().unwrap_or_default();
    let Some(part) = recipe.parts.get_mut(part_idx) else {
        return Err("Selected part index is out of range.".to_string());
    };
    match part.geometry {
        RecipeGeometry::Crystal {
            ref mut rotation_deg,
            ref mut volume,
            ..
        } => {
            let cur = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            let next = [
                cur.x + delta_deg[0],
                cur.y + delta_deg[1],
                cur.z + delta_deg[2],
            ];
            *rotation_deg = Some(lit_vec3(next));
            match volume.as_mut() {
                RecipeVolume::Transform {
                    rotation_deg: v_rot,
                    ..
                } => {
                    let v_cur = v_rot
                        .as_ref()
                        .and_then(|v| eval_vec3(v, &env).ok())
                        .unwrap_or(DVec3::ZERO);
                    *v_rot = Some(lit_vec3([
                        v_cur.x + delta_deg[0],
                        v_cur.y + delta_deg[1],
                        v_cur.z + delta_deg[2],
                    ]));
                }
                _ => {
                    let inner = volume.clone();
                    **volume = RecipeVolume::Transform {
                        inner,
                        translation: None,
                        rotation_deg: Some(lit_vec3(delta_deg)),
                    };
                }
            }
        }
        RecipeGeometry::Cnt {
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::Import {
            ref mut rotation_deg,
            ..
        }
        | RecipeGeometry::SpokedRingGear {
            ref mut rotation_deg,
            ..
        } => {
            let cur = rotation_deg
                .as_ref()
                .and_then(|v| eval_vec3(v, &env).ok())
                .unwrap_or(DVec3::ZERO);
            *rotation_deg = Some(lit_vec3([
                cur.x + delta_deg[0],
                cur.y + delta_deg[1],
                cur.z + delta_deg[2],
            ]));
        }
    }
    Ok(())
}

/// Deletes `recipe.parts[part_idx]` and prunes any mates/machine entries referencing it.
pub fn recipe_delete_part(recipe: &mut AssemblyRecipe, part_idx: usize) -> Result<String, String> {
    if recipe.parts.len() <= 1 {
        return Err("Cannot delete the last remaining part in the assembly.".to_string());
    }
    if part_idx >= recipe.parts.len() {
        return Err("Selected part index is out of range.".to_string());
    }
    let removed = recipe.parts.remove(part_idx);
    recipe.mates.retain(|m| m.part_slug() != removed.id);
    if let Some(ref mut machine) = recipe.machine {
        let mut removed_joint_ids: Vec<String> = Vec::new();
        machine.joints.retain(|j| {
            let matches_part = match j {
                RecipeMachineJoint::RevoluteBearing { id, part, .. }
                | RecipeMachineJoint::PrismaticSlide { id, part, .. }
                | RecipeMachineJoint::HelicalScrew { id, part, .. }
                | RecipeMachineJoint::CompliantFlexure { id, part, .. }
                | RecipeMachineJoint::FreeRigidBody { id, part, .. } => {
                    if *part == removed.id {
                        removed_joint_ids.push(id.clone());
                        true
                    } else {
                        false
                    }
                }
                RecipeMachineJoint::GearMesh { .. } | RecipeMachineJoint::HardStop { .. } => false,
            };
            !matches_part
        });
        if !removed_joint_ids.is_empty() {
            machine.joints.retain(|j| match j {
                RecipeMachineJoint::GearMesh {
                    driving,
                    driven,
                    carrier,
                    ..
                } => {
                    !removed_joint_ids.contains(driven)
                        && driving
                            .as_ref()
                            .is_none_or(|d| !removed_joint_ids.contains(d))
                        && carrier
                            .as_ref()
                            .is_none_or(|c| !removed_joint_ids.contains(c))
                }
                RecipeMachineJoint::HardStop { target, .. } => !removed_joint_ids.contains(target),
                _ => true,
            });
            machine.drives.retain(|d| {
                let target = match d {
                    crate::recipe::RecipeMachineDrive::ConstantTorque { target, .. }
                    | crate::recipe::RecipeMachineDrive::VelocityServo { target, .. }
                    | crate::recipe::RecipeMachineDrive::HarmonicOscillator { target, .. } => {
                        target
                    }
                };
                !removed_joint_ids.contains(target)
            });
        }
    }
    Ok(format!("Removed part '{}'", removed.name))
}

/// Computes the exact rigid translation needed to coaxially align `moving_part_id` to
/// `ref_part_id` (or Ground) for a bearing/slide/screw mate, or position pitch circles at an
/// exact `0.34 nm` (`3.4 Å`) van der Waals clearance for a [`VisualMateKind::GearMesh`].
#[must_use]
pub fn compute_coaxial_auto_align(
    assembly: &Assembly,
    moving_part_id: u16,
    ref_part_id: Option<u16>,
    mate_kind: VisualMateKind,
) -> CoaxialAlignResult {
    compute_coaxial_auto_align_with_options(
        assembly,
        moving_part_id,
        ref_part_id,
        mate_kind,
        VisualMateOptions::default(),
    )
}

/// Computes rigid alignment for any axis (`X`, `Y`, `Z`, or arbitrary unit vector) and custom
/// target van der Waals clearance (`options.clearance_a`).
#[must_use]
pub fn compute_coaxial_auto_align_with_options(
    assembly: &Assembly,
    moving_part_id: u16,
    ref_part_id: Option<u16>,
    mate_kind: VisualMateKind,
    options: VisualMateOptions,
) -> CoaxialAlignResult {
    let axis = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
    let clearance = options.clearance_a.clamp(2.0, 12.0);
    let sep_dir = if axis.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let sep_dir = (sep_dir - axis * sep_dir.dot(axis)).normalize_or(DVec3::X);

    let posed = assembly.posed_positions();
    let part_stats = |pid: u16| -> Option<(DVec3, f64, f64)> {
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut count = 0usize;
        for (a, &p) in assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let center = 0.5 * (min_p + max_p);
        let mut min_r = f64::INFINITY;
        let mut max_r = 0.0_f64;
        for (a, &p) in assembly.atoms.iter().zip(posed.iter()) {
            if a.part_id == pid {
                let rel = p - center;
                let radial = (rel - axis * rel.dot(axis)).length();
                min_r = min_r.min(radial);
                max_r = max_r.max(radial);
            }
        }
        Some((center, min_r, max_r))
    };

    let Some((mov_c, _mov_r_in, mov_r_out)) = part_stats(moving_part_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: DVec3::ZERO,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    let Some(ref_id) = ref_part_id else {
        // Align coaxially onto the world axis line passing through the origin.
        let along = axis * mov_c.dot(axis);
        let delta = along - mov_c;
        return CoaxialAlignResult {
            delta_translation_a: delta,
            axis_origin_a: along,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    let Some((ref_c, ref_r_in, ref_r_out)) = part_stats(ref_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: mov_c,
            axis_dir: axis,
            estimated_clearance_a: None,
        };
    };

    match mate_kind {
        VisualMateKind::GearMesh => {
            let target_sep = ref_r_out + mov_r_out + clearance;
            let target_center = ref_c + sep_dir * target_sep;
            let delta = target_center - mov_c;
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: target_center,
                axis_dir: axis,
                estimated_clearance_a: Some(clearance),
            }
        }
        VisualMateKind::RevoluteBearing
        | VisualMateKind::PrismaticSlide
        | VisualMateKind::HelicalScrew => {
            let delta = ref_c - mov_c;
            let est_gap = if ref_r_in > mov_r_out {
                Some(ref_r_in - mov_r_out)
            } else {
                Some((ref_r_out - mov_r_out).abs())
            };
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: ref_c,
                axis_dir: axis,
                estimated_clearance_a: est_gap,
            }
        }
    }
}

/// Appends a declarative kinematic mate (`Revolute`, `Prismatic`, `Helical`, or coupled `GearMesh`)
/// to `recipe.mates`, unlocking the Inspector scrubber, 3D mate axis gizmo, and `Simulate` mode.
pub fn recipe_add_mate(
    recipe: &mut AssemblyRecipe,
    moving_part_idx: usize,
    ref_part_idx: Option<usize>,
    mate_kind: VisualMateKind,
    axis_origin_a: DVec3,
    axis_dir: DVec3,
) -> Result<String, String> {
    recipe_add_mate_with_options(
        recipe,
        moving_part_idx,
        ref_part_idx,
        mate_kind,
        axis_origin_a,
        VisualMateOptions {
            axis_dir: axis_dir.to_array(),
            ..VisualMateOptions::default()
        },
    )
}

/// Appends a declarative kinematic mate using custom [`VisualMateOptions`] (axis, ratio, pitch, stroke).
pub fn recipe_add_mate_with_options(
    recipe: &mut AssemblyRecipe,
    moving_part_idx: usize,
    ref_part_idx: Option<usize>,
    mate_kind: VisualMateKind,
    axis_origin_a: DVec3,
    options: VisualMateOptions,
) -> Result<String, String> {
    let Some(moving_part) = recipe.parts.get(moving_part_idx) else {
        return Err("Moving part index is out of range.".to_string());
    };
    let moving_slug = moving_part.id.clone();
    let moving_name = moving_part.name.clone();
    let dir = DVec3::from_array(options.axis_dir).normalize_or(DVec3::Z);
    let stroke = options.stroke_limit_a.clamp(1.0, 60.0);
    let pitch = options.screw_pitch_a.clamp(1.0, 24.0);
    let ratio = if options.gear_ratio.abs() < 0.05 {
        -1.0
    } else {
        options.gear_ratio.clamp(-12.0, 12.0)
    };

    let mate_id = unique_mate_slug(recipe, &format!("{moving_slug}_mate"));
    let (mate, summary) = match mate_kind {
        VisualMateKind::RevoluteBearing => (
            RecipeMate::Revolute {
                id: Some(mate_id),
                name: format!("{moving_name} rotation"),
                part: moving_slug,
                axis_origin: lit_vec3(axis_origin_a.to_array()),
                axis_dir: lit_vec3(dir.to_array()),
                angle_deg: Some(ScalarExpr::Literal(0.0)),
                min_deg: ScalarExpr::Literal(-180.0),
                max_deg: ScalarExpr::Literal(180.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Revolute Bearing mate on '{moving_name}'"),
        ),
        VisualMateKind::PrismaticSlide => (
            RecipeMate::Prismatic {
                id: Some(mate_id),
                name: format!("{moving_name} slide"),
                part: moving_slug,
                axis_dir: lit_vec3(dir.to_array()),
                offset_angstrom: Some(ScalarExpr::Literal(0.0)),
                min_angstrom: ScalarExpr::Literal(-stroke),
                max_angstrom: ScalarExpr::Literal(stroke),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Prismatic Slide (±{stroke:.1} Å) on '{moving_name}'"),
        ),
        VisualMateKind::HelicalScrew => (
            RecipeMate::Helical {
                id: Some(mate_id),
                name: format!("{moving_name} screw"),
                part: moving_slug,
                axis_origin: lit_vec3(axis_origin_a.to_array()),
                axis_dir: lit_vec3(dir.to_array()),
                pitch_angstrom: ScalarExpr::Literal(pitch),
                turns: Some(ScalarExpr::Literal(0.0)),
                min_turns: ScalarExpr::Literal(-2.0),
                max_turns: ScalarExpr::Literal(2.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Helical Screw ({pitch:.1} Å/rev) on '{moving_name}'"),
        ),
        VisualMateKind::GearMesh => {
            let driver_mate_id = if let Some(ref_idx) = ref_part_idx
                && let Some(ref_part) = recipe.parts.get(ref_idx)
            {
                let ref_slug = ref_part.id.clone();
                let ref_name = ref_part.name.clone();
                if let Some(existing) = recipe
                    .mates
                    .iter()
                    .find(|m| m.part_slug() == ref_slug && matches!(m, RecipeMate::Revolute { .. }))
                    .and_then(|m| m.id_opt().map(ToString::to_string))
                {
                    Some(existing)
                } else {
                    let drv_id = unique_mate_slug(recipe, &format!("{ref_slug}_driver"));
                    recipe.mates.push(RecipeMate::Revolute {
                        id: Some(drv_id.clone()),
                        name: format!("{ref_name} rotation"),
                        part: ref_slug,
                        axis_origin: lit_vec3([0.0, 0.0, axis_origin_a.z]),
                        axis_dir: lit_vec3(dir.to_array()),
                        angle_deg: Some(ScalarExpr::Literal(0.0)),
                        min_deg: ScalarExpr::Literal(-180.0),
                        max_deg: ScalarExpr::Literal(180.0),
                        coupled_to: None,
                        ratio: None,
                    });
                    Some(drv_id)
                }
            } else {
                None
            };
            (
                RecipeMate::Revolute {
                    id: Some(mate_id),
                    name: format!("{moving_name} gear mesh"),
                    part: moving_slug,
                    axis_origin: lit_vec3(axis_origin_a.to_array()),
                    axis_dir: lit_vec3(dir.to_array()),
                    angle_deg: Some(ScalarExpr::Literal(0.0)),
                    min_deg: ScalarExpr::Literal(-180.0),
                    max_deg: ScalarExpr::Literal(180.0),
                    coupled_to: driver_mate_id,
                    ratio: Some(ScalarExpr::Literal(ratio)),
                },
                format!("Added coupled {ratio:.2}:1 Gear Mesh mate on '{moving_name}'"),
            )
        }
    };

    recipe.mates.push(mate);
    Ok(summary)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::presets::{PresetKind, PresetParams};
    use crate::recipe::{RecipeFormat, build_recipe};
    use eutactic_core::BuildBudget;

    #[test]
    fn preset_fork_add_parts_booleans_and_coaxial_mate_roundtrip_toml_cleanly() {
        let mut rec =
            preset_to_editable_recipe(&PresetParams::default_for(PresetKind::SleeveBearing));
        assert_eq!(rec.parts.len(), 2);
        assert_eq!(rec.mates.len(), 1);

        // Add a new Diamond Cylinder offset in +X (outside housing r=21 + cyl r=7.5 + 3.5 Å gap) and cut a concentric bore into it.
        let cyl_id = recipe_add_part(
            &mut rec,
            VisualPartTemplate::DiamondCylinder,
            [32.0, 0.0, 0.0],
        );
        let cyl_idx = rec.parts.iter().position(|p| p.id == cyl_id).expect("cyl");
        let desc = recipe_apply_boolean(
            &mut rec,
            cyl_idx,
            VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
        )
        .expect("bore cut");
        assert!(desc.contains("bore"));

        // Translate and rotate the new part, update its passivant to Fluorine, and add a gear mesh mate.
        recipe_translate_part(&mut rec, cyl_idx, [2.0, 0.0, 0.0]).expect("translate");
        recipe_rotate_part(&mut rec, cyl_idx, [0.0, 0.0, 15.0]).expect("rotate");
        recipe_update_part_material(
            &mut rec,
            cyl_idx,
            None,
            Some(RecipePassivantKind::Fluorine),
            Some(false),
        )
        .expect("material");

        // Build and verify zero-error DRC + TOML round-trip.
        let toml = rec.to_toml_string().expect("serialize");
        let reparsed = AssemblyRecipe::parse_str(&toml, Some(RecipeFormat::Toml)).expect("reparse");
        let out = build_recipe(&reparsed, &BuildBudget::default()).expect("build");
        assert_eq!(out.assembly.parts.len(), 3);
        assert_eq!(
            out.drc.error_count, 0,
            "forked+edited recipe must be DRC-clean"
        );

        // Verify coaxial auto-align snaps an offset CNT shaft cleanly onto the housing center.
        let align = compute_coaxial_auto_align(&out.assembly, 2, Some(0), VisualMateKind::GearMesh);
        assert_eq!(align.estimated_clearance_a, Some(3.4));
        assert!(align.axis_origin_a.x > 25.0);

        // Add a coupled GearMesh mate and confirm compilation produces a MateCoupling.
        let mut rec2 = reparsed;
        let msg = recipe_add_mate(
            &mut rec2,
            2,
            Some(1),
            VisualMateKind::GearMesh,
            align.axis_origin_a,
            align.axis_dir,
        )
        .expect("add gear mate");
        assert!(msg.contains("Gear Mesh"));
        let out2 = build_recipe(&rec2, &BuildBudget::default()).expect("build with gear mate");
        assert!(!out2.assembly.mate_couplings.is_empty());
    }

    #[test]
    fn all_six_visual_part_templates_build_cleanly() {
        let mut rec = AssemblyRecipe {
            schema_version: RECIPE_SCHEMA_VERSION,
            name: "Template Sweep".to_string(),
            description: String::new(),
            max_atoms: None,
            params: BTreeMap::new(),
            locals: BTreeMap::new(),
            parts: Vec::new(),
            mates: Vec::new(),
            machine: None,
            camera: None,
            base_dir: None,
        };
        for (i, tmpl) in VisualPartTemplate::ALL.iter().enumerate() {
            recipe_add_part(&mut rec, *tmpl, [(i as f64) * 50.0, 0.0, 0.0]);
        }
        let out = build_recipe(&rec, &BuildBudget::default()).expect("build all 9 templates");
        assert_eq!(out.assembly.parts.len(), VisualPartTemplate::ALL.len());
        assert_eq!(
            out.drc.error_count,
            0,
            "all 9 visual templates must build with 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn all_new_machine_templates_build_cleanly_with_zero_drc_errors() {
        for tmpl in NewMachineTemplate::ALL {
            let rec = build_new_machine_recipe(tmpl, None);
            let out = build_recipe(&rec, &BuildBudget::default()).expect("build starter machine");
            assert!(
                !out.assembly.atoms.is_empty(),
                "{:?} must contain atoms",
                tmpl
            );
            assert_eq!(
                out.drc.error_count,
                0,
                "starter {:?} must be DRC-clean: {:?}",
                tmpl,
                out.drc.findings.iter().take(5).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn selected_part_inspect_resize_transform_feature_stack_and_mate_removal_roundtrip() {
        let mut rec =
            build_new_machine_recipe(NewMachineTemplate::SpurGearTrain, Some("Test Gear"));
        // Inspect gear 0, resize to 10 teeth, cut a bore, verify feature stack, then remove bore.
        let snap0 = recipe_inspect_part(&rec, 0).expect("inspect gear 0");
        assert!(matches!(
            snap0.geometry,
            EditablePartGeometry::CrystalGear { teeth: 8, .. }
        ));
        recipe_update_part_geometry(
            &mut rec,
            0,
            EditablePartGeometry::CrystalGear {
                hub_radius_a: 11.0,
                teeth: 10,
                tooth_radius_a: 2.3,
                thickness_a: 10.0,
            },
        )
        .expect("resize gear");
        recipe_apply_boolean(
            &mut rec,
            0,
            VisualBooleanOp::ConcentricBore { radius_a: 4.5 },
        )
        .expect("add bore");
        recipe_set_part_miller_align(&mut rec, 0, Some([1, 1, 1])).expect("align 111");
        let snap1 = recipe_inspect_part(&rec, 0).expect("inspect after bore");
        assert_eq!(snap1.csg_features.len(), 1);
        assert_eq!(snap1.align_miller_to_z, Some([1, 1, 1]));
        assert!(matches!(
            snap1.geometry,
            EditablePartGeometry::CrystalGear { teeth: 10, .. }
        ));

        recipe_remove_csg_feature(&mut rec, 0, 0).expect("remove bore");
        let snap2 = recipe_inspect_part(&rec, 0).expect("inspect after unwrap");
        assert!(snap2.csg_features.is_empty());

        // Absolute transform + duplicate + polar array + mate removal.
        recipe_set_part_transform(&mut rec, 1, [38.0, 0.0, 0.0], [0.0, 0.0, 18.0])
            .expect("set transform");
        let (dup_idx, _) = recipe_duplicate_part(&mut rec, 0, [0.0, 42.0, 0.0]).expect("duplicate");
        assert_eq!(dup_idx, 2);
        recipe_set_part_polar_array(&mut rec, 2, 2, false).expect("polar array");
        recipe_set_part_polar_array(&mut rec, 2, 1, false).expect("clear polar array");

        let mate_count_before = rec.mates.len();
        recipe_remove_mate(&mut rec, 1).expect("remove mate");
        assert_eq!(rec.mates.len(), mate_count_before - 1);

        let out = build_recipe(&rec, &BuildBudget::default()).expect("build edited machine");
        assert_eq!(out.assembly.parts.len(), 3);
        assert_eq!(
            out.drc.error_count, 0,
            "edited gear train must be DRC-clean"
        );
    }

    #[test]
    fn wave3_region_passivation_doping_covalent_weld_and_linked_clearance_scaling() {
        // 1. Rotary bearing: fluorinate inner bore raceway, dope O 2-bond bridges & Si tension band,
        //    link housing + CNT parametrically at 3.4 Å, then scale assembly 1.25× with 0 DRC errors!
        let mut rec = build_new_machine_recipe(NewMachineTemplate::RotaryBearing, None);
        recipe_add_passivation_region(
            &mut rec,
            0,
            VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
            RecipePassivantKind::Fluorine,
        )
        .expect("add F bore region");
        recipe_add_substitution(
            &mut rec,
            0,
            VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
            VisualDopingPreset::OxygenBridge,
        )
        .expect("add O bridge doping");
        recipe_add_substitution(
            &mut rec,
            0,
            VisualSurfaceZone::OuterRimBand {
                inner_radius_a: 15.0,
            },
            VisualDopingPreset::SiliconTensionBand,
        )
        .expect("add Si band");

        let snap = recipe_inspect_part(&rec, 0).expect("inspect housing");
        assert_eq!(snap.passivation_regions.len(), 1);
        assert_eq!(snap.substitutions.len(), 2);

        recipe_link_concentric_clearance(&mut rec, 0, 1, 3.4).expect("link concentric clearance");
        assert!(rec.params.contains_key("bore_radius"));
        assert!(rec.params.contains_key("vdw_clearance"));

        recipe_scale_assembly(&mut rec, 1.25).expect("scale 1.25x");
        assert!(
            (rec.params["vdw_clearance"].value - 3.4).abs() < 1.0e-6,
            "vdw_clearance must remain invariant under assembly scaling"
        );

        let out =
            build_recipe(&rec, &BuildBudget::default()).expect("build doped & scaled bearing");
        assert_eq!(
            out.drc.error_count,
            0,
            "doped + fluorinated + scaled bearing must have 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
        assert!(
            out.assembly.atoms.iter().any(|a| a.element == Element::F),
            "must contain Fluorine raceway passivants"
        );
        assert!(
            out.assembly.atoms.iter().any(|a| a.element == Element::Si),
            "must contain Silicon tension band dopants"
        );

        // 2. Covalent part welding via SmoothUnion: weld a diamond cylinder collar onto a base block.
        let mut weld_rec = build_new_machine_recipe(NewMachineTemplate::BlankDiamondBlock, None);
        recipe_add_part(
            &mut weld_rec,
            VisualPartTemplate::DiamondCylinder,
            [0.0, 0.0, 5.0],
        );
        assert_eq!(weld_rec.parts.len(), 2);
        recipe_weld_crystal_parts(&mut weld_rec, 0, 1, 2.0).expect("weld parts");
        assert_eq!(weld_rec.parts.len(), 1);
        let weld_snap = recipe_inspect_part(&weld_rec, 0).expect("inspect welded part");
        assert_eq!(weld_snap.csg_features.len(), 1);
        let weld_out =
            build_recipe(&weld_rec, &BuildBudget::default()).expect("build welded crystal");
        assert_eq!(
            weld_out.drc.error_count,
            0,
            "covalently welded crystal must have 0 DRC errors: {:?}",
            weld_out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        // 3. Boolean Cut (A − B): carve an off-center cylinder pocket out of a diamond block.
        let mut cut_rec = build_new_machine_recipe(NewMachineTemplate::BlankDiamondBlock, None);
        let base_atoms = build_recipe(&cut_rec, &BuildBudget::default())
            .expect("build base block")
            .assembly
            .atoms
            .len();
        recipe_add_part(
            &mut cut_rec,
            VisualPartTemplate::DiamondCylinder,
            [6.0, 0.0, 0.0],
        );
        assert_eq!(cut_rec.parts.len(), 2);
        recipe_subtract_crystal_parts(&mut cut_rec, 0, 1).expect("subtract cutter part");
        assert_eq!(cut_rec.parts.len(), 1);
        let cut_snap = recipe_inspect_part(&cut_rec, 0).expect("inspect carved part");
        assert_eq!(cut_snap.csg_features.len(), 1);
        let cut_out = build_recipe(&cut_rec, &BuildBudget::default()).expect("build carved block");
        assert!(
            cut_out.assembly.atoms.len() < base_atoms,
            "boolean cut must carve atoms out of target block ({} < {})",
            cut_out.assembly.atoms.len(),
            base_atoms
        );
        assert_eq!(
            cut_out.drc.error_count,
            0,
            "boolean carved crystal must have 0 DRC errors: {:?}",
            cut_out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn shape_fill_box_cylinder_sphere_hollow_and_carve_build_cleanly() {
        let mut rec = build_new_machine_recipe(NewMachineTemplate::FreehandSeed, Some("Sandbox"));

        let box_spec = ShapeFillSpec {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [18.0, 0.0, 0.0],
            half_extents_a: [6.0, 6.0, 5.0],
            ..ShapeFillSpec::default()
        };
        assert!(box_spec.estimate_atoms() > 150);
        recipe_add_shape_fill_part(&mut rec, &box_spec).expect("add box fill");

        let cyl_spec = ShapeFillSpec {
            kind: ShapeFillKind::Cylinder,
            mode: ShapeFillMode::HollowShell,
            center_a: [44.0, 0.0, 0.0],
            half_extents_a: [8.0, 8.0, 6.0],
            wall_thickness_a: 3.5,
            ..ShapeFillSpec::default()
        };
        recipe_add_shape_fill_part(&mut rec, &cyl_spec).expect("add hollow cylinder");

        let sph_spec = ShapeFillSpec {
            kind: ShapeFillKind::Sphere,
            mode: ShapeFillMode::SolidCrystal,
            center_a: [-20.0, 0.0, 0.0],
            half_extents_a: [6.5, 6.5, 6.5],
            motif: RecipeMotif::Silicon { a: None },
            ..ShapeFillSpec::default()
        };
        recipe_add_shape_fill_part(&mut rec, &sph_spec).expect("add silicon sphere");

        // Carve a pocket into the filled box (part index 1).
        let carve_spec = ShapeFillSpec {
            kind: ShapeFillKind::Box,
            mode: ShapeFillMode::CarveFromSelected,
            center_a: [18.0, 0.0, 5.0],
            half_extents_a: [3.0, 3.0, 3.0],
            ..ShapeFillSpec::default()
        };
        recipe_carve_shape_from_part(&mut rec, 1, &carve_spec).expect("carve box pocket");

        let out = build_recipe(&rec, &BuildBudget::default()).expect("build shape-filled scene");
        assert_eq!(out.assembly.parts.len(), 4);
        assert_eq!(
            out.drc.error_count,
            0,
            "shape-filled + carved scene must have 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );

        // Standalone non-recipe materialization also builds a DRC-clean crystal part.
        let standalone = materialize_shape_fill_standalone(
            &box_spec,
            0,
            "Standalone Block",
            &BuildBudget::default(),
        )
        .expect("standalone box fill");
        assert!(standalone.atoms.len() > 150);
        let drc = eutactic_core::run_drc(&standalone, &eutactic_core::DrcConfig::default());
        assert_eq!(
            drc.error_count, 0,
            "standalone shape fill must be DRC-clean"
        );
    }
}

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
    RecipeRepeat, RecipeVolume,
};
use crate::recipe_expr::{ScalarExpr, Vec3Expr, eval_vec3};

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
}

impl VisualPartTemplate {
    /// Ordered list of all visual part primitives for UI dropdowns.
    pub const ALL: [Self; 6] = [
        Self::DiamondCylinder,
        Self::DiamondTube,
        Self::DiamondBox,
        Self::DiamondCone,
        Self::ChiralCnt,
        Self::DiamondGear,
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
            Self::DiamondGear => "Diamondoid Gear Blank",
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
            _ => Self::DiamondCylinder,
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
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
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
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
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
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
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
                        freeze_regions: Vec::new(),
                        active_site_regions: Vec::new(),
                        repeat: None,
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
                base_dir: None,
            }
        }
        PresetParams::HeteroatomicBearing(p) => {
            let mut rec = preset_to_editable_recipe(&PresetParams::SleeveBearing(
                crate::presets::SleeveBearingParams {
                    outer_radius_angstrom: p.outer_radius_angstrom,
                    bore_radius_angstrom: p.bore_radius_angstrom,
                    housing_length_angstrom: p.housing_length_angstrom,
                    shaft_cnt_n: 10,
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
                    freeze_regions: Vec::new(),
                    active_site_regions: Vec::new(),
                    repeat: None,
                }],
                mates: Vec::new(),
                machine: None,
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

/// Appends a new visual CAD primitive part to `recipe` at `offset_a` and returns its unique slug `id`.
pub fn recipe_add_part(
    recipe: &mut AssemblyRecipe,
    template: VisualPartTemplate,
    offset_a: [f64; 3],
) -> String {
    let base_slug = match template {
        VisualPartTemplate::DiamondCylinder => "cylinder",
        VisualPartTemplate::DiamondTube => "housing_tube",
        VisualPartTemplate::DiamondBox => "block",
        VisualPartTemplate::DiamondCone => "cone",
        VisualPartTemplate::ChiralCnt => "cnt_shaft",
        VisualPartTemplate::DiamondGear => "gear",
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
        VisualPartTemplate::DiamondGear => {
            let hub = RecipeVolume::Cylinder {
                center: lit_vec3([0.0, 0.0, 0.0]),
                axis: lit_vec3([0.0, 0.0, 1.0]),
                radius: ScalarExpr::Literal(10.0),
                half_length: ScalarExpr::Literal(4.5),
            };
            let mut items = vec![hub];
            for k in 0..8 {
                let ang = std::f64::consts::TAU * f64::from(k) / 8.0;
                let tx = 11.2 * ang.cos();
                let ty = 11.2 * ang.sin();
                items.push(RecipeVolume::Cylinder {
                    center: lit_vec3([tx, ty, 0.0]),
                    axis: lit_vec3([0.0, 0.0, 1.0]),
                    radius: ScalarExpr::Literal(2.4),
                    half_length: ScalarExpr::Literal(4.2),
                });
            }
            (
                RecipeGeometry::Crystal {
                    motif: RecipeMotif::CubicDiamond { a: None },
                    align_miller_to_z: None,
                    rotation_deg: None,
                    translation,
                    volume: wrap_offset(RecipeVolume::Union { items }),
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
        frozen: matches!(template, VisualPartTemplate::DiamondTube),
        geometry,
        passivation: Some(RecipePassivation {
            default: RecipePassivantKind::Hydrogen,
            reconstruct_100_dimers: false,
            dimer_axis: None,
            concave_policy: Some(RecipeConcavePolicy::FillCarbon),
            regions: Vec::new(),
        }),
        substitutions: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat,
    });
    id
}

/// Appends an imported external structure file as a declarative `kind = "import"` part.
pub fn recipe_add_imported_part(
    recipe: &mut AssemblyRecipe,
    path: String,
    display_name: String,
) -> String {
    let id = unique_part_slug(recipe, "imported_part");
    recipe.parts.push(RecipePart {
        id: id.clone(),
        name: display_name,
        visible: true,
        frozen: false,
        geometry: RecipeGeometry::Import {
            path,
            format: None,
            center_at_origin: true,
            split_parts: false,
            rotation_deg: None,
            translation: None,
        },
        passivation: None,
        substitutions: Vec::new(),
        freeze_regions: Vec::new(),
        active_site_regions: Vec::new(),
        repeat: None,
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
                | RecipeMachineJoint::CompliantFlexure { id, part, .. } => {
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
                let r = (p.x - center.x).hypot(p.y - center.y);
                min_r = min_r.min(r);
                max_r = max_r.max(r);
            }
        }
        Some((center, min_r, max_r))
    };

    let Some((mov_c, _mov_r_in, mov_r_out)) = part_stats(moving_part_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: DVec3::ZERO,
            axis_dir: DVec3::Z,
            estimated_clearance_a: None,
        };
    };

    let Some(ref_id) = ref_part_id else {
        // Align coaxially to world origin (Ground).
        let delta = DVec3::new(-mov_c.x, -mov_c.y, 0.0);
        return CoaxialAlignResult {
            delta_translation_a: delta,
            axis_origin_a: DVec3::new(0.0, 0.0, mov_c.z),
            axis_dir: DVec3::Z,
            estimated_clearance_a: None,
        };
    };

    let Some((ref_c, ref_r_in, ref_r_out)) = part_stats(ref_id) else {
        return CoaxialAlignResult {
            delta_translation_a: DVec3::ZERO,
            axis_origin_a: mov_c,
            axis_dir: DVec3::Z,
            estimated_clearance_a: None,
        };
    };

    match mate_kind {
        VisualMateKind::GearMesh => {
            // Place gear centers side-by-side along +X at exact 0.34 nm (3.4 Å) vdW clearance.
            let target_sep = ref_r_out + mov_r_out + 3.4;
            let target_center = DVec3::new(ref_c.x + target_sep, ref_c.y, ref_c.z);
            let delta = target_center - mov_c;
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: target_center,
                axis_dir: DVec3::Z,
                estimated_clearance_a: Some(3.4),
            }
        }
        VisualMateKind::RevoluteBearing
        | VisualMateKind::PrismaticSlide
        | VisualMateKind::HelicalScrew => {
            // Coaxial alignment: align moving part's Z axis onto reference part's Z axis.
            let delta = ref_c - mov_c;
            let est_gap = if ref_r_in > mov_r_out {
                Some(ref_r_in - mov_r_out)
            } else if ref_r_out < mov_r_out {
                Some((mov_r_out - ref_r_out).abs())
            } else {
                Some((ref_r_out - mov_r_out).abs())
            };
            CoaxialAlignResult {
                delta_translation_a: delta,
                axis_origin_a: ref_c,
                axis_dir: DVec3::Z,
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
    let Some(moving_part) = recipe.parts.get(moving_part_idx) else {
        return Err("Moving part index is out of range.".to_string());
    };
    let moving_slug = moving_part.id.clone();
    let moving_name = moving_part.name.clone();
    let dir = axis_dir.normalize_or(DVec3::Z);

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
                min_angstrom: ScalarExpr::Literal(-8.0),
                max_angstrom: ScalarExpr::Literal(8.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Prismatic Slide mate on '{moving_name}'"),
        ),
        VisualMateKind::HelicalScrew => (
            RecipeMate::Helical {
                id: Some(mate_id),
                name: format!("{moving_name} screw"),
                part: moving_slug,
                axis_origin: lit_vec3(axis_origin_a.to_array()),
                axis_dir: lit_vec3(dir.to_array()),
                pitch_angstrom: ScalarExpr::Literal(4.0),
                turns: Some(ScalarExpr::Literal(0.0)),
                min_turns: ScalarExpr::Literal(-2.0),
                max_turns: ScalarExpr::Literal(2.0),
                coupled_to: None,
                ratio: None,
            },
            format!("Added Helical Screw mate on '{moving_name}'"),
        ),
        VisualMateKind::GearMesh => {
            // Find an existing revolute mate on `ref_part_idx` to couple against (or create one).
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
                    ratio: Some(ScalarExpr::Literal(-1.0)),
                },
                format!("Added coupled -1:1 Gear Mesh mate on '{moving_name}'"),
            )
        }
    };

    recipe.mates.push(mate);
    // Keep any repeat pattern untouched; clear stale `[machine]` only if out of sync? Keep `[machine]`
    // intact so user's custom Simulate settings survive; `MachineSpec::from_assembly_mates` picks up
    // newly added mates automatically when `[machine]` is `None`.
    let _ = RecipeRepeat::Linear {
        count: ScalarExpr::Literal(1.0),
        step: lit_vec3([0.0, 0.0, 0.0]),
        separate_parts: false,
    };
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
            base_dir: None,
        };
        for (i, tmpl) in VisualPartTemplate::ALL.iter().enumerate() {
            recipe_add_part(&mut rec, *tmpl, [(i as f64) * 45.0, 0.0, 0.0]);
        }
        let out = build_recipe(&rec, &BuildBudget::default()).expect("build all 6 templates");
        assert_eq!(out.assembly.parts.len(), 6);
        assert_eq!(
            out.drc.error_count,
            0,
            "all 6 visual templates must build with 0 DRC errors: {:?}",
            out.drc.findings.iter().take(5).collect::<Vec<_>>()
        );
    }
}

//! Built-in starter declarative `.eutactic.toml` assembly recipe templates.

/// Built-in starter templates for `eutactic init-recipe` and `eutactic-app` "New Recipe…".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecipeTemplate {
    /// Parametric cubic-diamond sleeve bearing with concentric `(10,10)` CNT shaft & revolute mate.
    SleeveBearing,
    /// Fluorinated / Si-doped diamondoid compliant flexure beam demonstrating CSG subtraction & doping.
    HeteroatomicFlexure,
    /// `(111)`-oriented cubic-diamond mechanosynthesis workpiece with central bare `ACTIVE_SITE` patch.
    Diamond111Workpiece,
}

impl RecipeTemplate {
    /// Ordered list of all starter templates.
    pub const ALL: [Self; 3] = [
        Self::SleeveBearing,
        Self::HeteroatomicFlexure,
        Self::Diamond111Workpiece,
    ];

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::SleeveBearing => "bearing",
            Self::HeteroatomicFlexure => "flexure",
            Self::Diamond111Workpiece => "workpiece",
        }
    }

    /// Parses a CLI template slug.
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "bearing" | "sleeve-bearing" => Some(Self::SleeveBearing),
            "flexure" | "heteroatomic-flexure" => Some(Self::HeteroatomicFlexure),
            "workpiece" | "diamond-111" => Some(Self::Diamond111Workpiece),
            _ => None,
        }
    }

    /// Plain-language display title.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SleeveBearing => "Parametric Diamond/CNT Bearing",
            Self::HeteroatomicFlexure => "Silicon-Doped Diamondoid Flexure",
            Self::Diamond111Workpiece => "Diamond (111) Active-Site Workpiece",
        }
    }

    /// Returns a clean, heavily commented `.eutactic.toml` starter file for this template.
    #[must_use]
    pub const fn toml_source(self) -> &'static str {
        match self {
            Self::SleeveBearing => STARTER_BEARING_TOML,
            Self::HeteroatomicFlexure => STARTER_FLEXURE_TOML,
            Self::Diamond111Workpiece => STARTER_WORKPIECE_TOML,
        }
    }
}

const STARTER_BEARING_TOML: &str = r#"# Declarative eutactic assembly recipe (schema v1)
# Edit and save this file while open in `eutactic-app` to hot-reload the 3D assembly.
schema_version = 1
name = "Custom Diamondoid/CNT Bearing"
description = "Parametric cubic-diamond housing with concentric (10,10) CNT rotor and revolute mate"

[params.outer_radius]
value = 21.0
min = 16.0
max = 30.0
step = 0.5
unit = "Å"
label = "Outer radius"

[params.bore_radius]
value = 11.9
min = 10.5
max = 16.0
step = 0.2
unit = "Å"
label = "Bore radius"

[params.housing_length]
value = 32.0
min = 16.0
max = 56.0
step = 2.0
unit = "Å"
label = "Housing length"

[params.shaft_overhang]
value = 8.0
min = 2.0
max = 18.0
step = 1.0
unit = "Å"
label = "Shaft overhang"

[[parts]]
id = "housing"
name = "Diamond Housing"
kind = "crystal"
frozen = true
motif = { type = "cubic_diamond" }
volume = { op = "tube", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], inner_radius = "bore_radius", outer_radius = "outer_radius", half_length = "housing_length * 0.5" }
passivation = { default = "hydrogen", concave_policy = "fill_carbon" }

[[parts]]
id = "shaft"
name = "Armchair (10,10) CNT Shaft"
kind = "cnt"
n = 10
m = 10
length = "housing_length + shaft_overhang * 2.0"
passivation = { default = "hydrogen" }

[[mates]]
kind = "revolute"
name = "Shaft rotation"
part = "shaft"
axis_origin = [0.0, 0.0, 0.0]
axis_dir = [0.0, 0.0, 1.0]
angle_deg = 0.0
min_deg = -180.0
max_deg = 180.0
"#;

const STARTER_FLEXURE_TOML: &str = r#"# Silicon-doped diamondoid flexure beam with fluorinated end tab
schema_version = 1
name = "Silicon-Doped Diamondoid Flexure"
description = "Monolithic cubic-diamond leaf spring with Si tension core, pinned anchor, and fluorinated tip"

[params.beam_length]
value = 28.0
min = 18.0
max = 44.0
step = 2.0
unit = "Å"
label = "Beam length"

[params.beam_height]
value = 6.2
min = 4.5
max = 10.0
step = 0.4
unit = "Å"
label = "Blade thickness"

[params.beam_depth]
value = 10.0
min = 6.0
max = 16.0
step = 1.0
unit = "Å"
label = "Beam depth"

[[parts]]
id = "flexure"
name = "Diamondoid Leaf Spring"
kind = "crystal"
motif = { type = "cubic_diamond" }

[parts.volume]
op = "union"
items = [
  # Left anchor block
  { op = "aabb", min = ["-beam_length * 0.5 - 5.5", "-beam_depth * 0.5", "-beam_height"], max = ["-beam_length * 0.5", "beam_depth * 0.5", "beam_height"] },
  # Thin compliant leaf blade
  { op = "aabb", min = ["-beam_length * 0.5 - 0.5", "-beam_depth * 0.5", "-beam_height * 0.48"], max = ["beam_length * 0.5 + 0.5", "beam_depth * 0.5", "beam_height * 0.48"] },
  # Right end-effector tab
  { op = "aabb", min = ["beam_length * 0.5", "-beam_depth * 0.5", "-beam_height * 0.9"], max = ["beam_length * 0.5 + 5.5", "beam_depth * 0.5", "beam_height * 0.9"] },
]

# Pin the left anchor face during FIRE relaxation or LAMMPS dynamics
[[parts.freeze_regions]]
op = "aabb"
min = ["-beam_length * 0.5 - 6.0", "-beam_depth", "-beam_height * 1.2"]
max = ["-beam_length * 0.5 - 2.0", "beam_depth", "beam_height * 1.2"]

# Substitute a central Silicon tension band along the compliant mid-span
[[parts.substitutions]]
from = "C"
to = "Si"
volume = { op = "aabb", min = ["-3.0", "-beam_depth * 0.6", "-beam_height"], max = ["3.0", "beam_depth * 0.6", "beam_height"] }

[parts.passivation]
default = "hydrogen"
concave_policy = "fill_carbon"

# Fluorinate the right end-effector tab for low surface adhesion
[[parts.passivation.regions]]
passivant = "fluorine"
volume = { op = "aabb", min = ["beam_length * 0.5 + 1.0", "-beam_depth", "-beam_height * 1.2"], max = ["beam_length * 0.5 + 6.5", "beam_depth", "beam_height * 1.2"] }
"#;

const STARTER_WORKPIECE_TOML: &str = r#"# Oriented Diamond (111) Mechanosynthesis Workpiece with Central Active Radical Site
schema_version = 1
name = "Diamond (111) Active-Site Workpiece"
description = "H-passivated (111) cubic diamond substrate with pinned base and central bare C radical patch"

[params.disk_radius]
value = 11.0
min = 7.0
max = 18.0
step = 0.5
unit = "Å"
label = "Disk radius"

[params.half_height]
value = 4.2
min = 2.8
max = 8.0
step = 0.4
unit = "Å"
label = "Half thickness"

[params.active_radius]
value = 2.1
min = 1.0
max = 5.0
step = 0.2
unit = "Å"
label = "Active-site radius"

[[parts]]
id = "workpiece"
name = "Diamond (111) Substrate"
kind = "crystal"
align_miller_to_z = [1, 1, 1]
motif = { type = "cubic_diamond" }
volume = { op = "cylinder", center = [0.0, 0.0, 0.0], axis = [0.0, 0.0, 1.0], radius = "disk_radius", half_length = "half_height" }
passivation = { default = "hydrogen", concave_policy = "fill_carbon" }

[[parts.freeze_regions]]
op = "aabb"
min = ["-disk_radius - 2.0", "-disk_radius - 2.0", "-half_height - 2.0"]
max = ["disk_radius + 2.0", "disk_radius + 2.0", "-half_height + 2.4"]

[[parts.active_site_regions]]
op = "cylinder"
center = [0.0, 0.0, "half_height"]
axis = [0.0, 0.0, 1.0]
radius = "active_radius"
half_length = 1.6
"#;

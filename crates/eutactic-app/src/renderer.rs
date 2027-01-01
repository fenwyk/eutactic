//! Zero-copy shared-device `wgpu 31` analytical ray-impostor renderer for `eutactic-app`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eutactic_core::{
    Aabb, Assembly, AtomFlags, DfmReport, DfmSiteStatus, DrcReport, DrcSeverity, DynamicBond,
    Element, SpatialHash, SubboxRole,
};
use glam::{DVec3, Vec3};

use crate::camera::OrbitCamera;

const IMPOSTOR_WGSL: &str = include_str!("impostors.wgsl");

/// Diagnostic visualization lens for the 3D atomic viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewportLens {
    /// Standard CPK chemical element colors.
    ElementCpk = 0,
    /// Distinct color per subassembly part.
    Subassembly = 1,
    /// Inter-part nearest-neighbor van der Waals clearance color ramp.
    ClearanceMap = 2,
    /// Dims healthy atoms and highlights Atomic DRC violations.
    AtomicDrc = 3,
    /// Per-atom covalent & repulsive steric strain energy heatmap (`eV/atom`).
    StrainEnergy = 4,
    /// Per-atom net force magnitude heatmap (`eV/Å`).
    ResidualForce = 5,
    /// 5-axis mechanosynthetic tooltip reachability (Clear / Tight / Blocked / Interior).
    AtomicDfm = 6,
    /// M5b Multiscale sub-box boundary roles (Active / Arm Spring-Coupled / Fixed Base / Cap H).
    SubboxCoupling = 7,
    /// Per-atom displacement heatmap from `Compare Relaxed Structure…` (LAMMPS / SAMSON round-trip).
    RelaxedDrift = 8,
    /// Per-atom partial electrostatic charge diverging map (`δ−` crimson ↔ neutral ↔ `δ+` cobalt).
    SurfaceCharge = 9,
}

impl ViewportLens {
    /// Ordered list of all lenses for toolbar selectors.
    pub const ALL: [Self; 10] = [
        Self::ElementCpk,
        Self::Subassembly,
        Self::ClearanceMap,
        Self::AtomicDrc,
        Self::StrainEnergy,
        Self::ResidualForce,
        Self::AtomicDfm,
        Self::SubboxCoupling,
        Self::RelaxedDrift,
        Self::SurfaceCharge,
    ];

    /// Plain-language display label for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ElementCpk => "Element (CPK)",
            Self::Subassembly => "Subassemblies",
            Self::ClearanceMap => "Clearance Map",
            Self::AtomicDrc => "Atomic DRC",
            Self::StrainEnergy => "Strain Energy",
            Self::ResidualForce => "Residual Force",
            Self::AtomicDfm => "Atomic DFM (Reach)",
            Self::SubboxCoupling => "Sub-Box Coupling",
            Self::RelaxedDrift => "Relaxed Drift",
            Self::SurfaceCharge => "Surface Charge",
        }
    }

    /// Converts a `Select` index into a [`ViewportLens`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Subassembly,
            2 => Self::ClearanceMap,
            3 => Self::AtomicDrc,
            4 => Self::StrainEnergy,
            5 => Self::ResidualForce,
            6 => Self::AtomicDfm,
            7 => Self::SubboxCoupling,
            8 => Self::RelaxedDrift,
            9 => Self::SurfaceCharge,
            _ => Self::ElementCpk,
        }
    }
}

/// 3D atomic geometry representation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderStyle {
    /// Solid architectural spheres at full van der Waals radii (`0.95 × vdW`) with cavity AO.
    SpaceFilling = 0,
    /// Classic ball-and-stick representation (`0.38 × vdW` + covalent bond cylinders).
    BallAndStick = 1,
    /// Minimalist covalent lattice wireframe (`0.20 Å` nodes + thick covalent bonds).
    CovalentLattice = 2,
}

impl RenderStyle {
    /// Ordered list of all representation styles for toolbar selectors.
    pub const ALL: [Self; 3] = [
        Self::SpaceFilling,
        Self::BallAndStick,
        Self::CovalentLattice,
    ];

    /// Plain-language display name for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::SpaceFilling => "Space-Filling (vdW)",
            Self::BallAndStick => "Ball & Stick",
            Self::CovalentLattice => "Covalent Lattice",
        }
    }

    /// Converts a dropdown index into a [`RenderStyle`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::BallAndStick,
            2 => Self::CovalentLattice,
            _ => Self::SpaceFilling,
        }
    }
}

/// Explicit visual kind for 3D mechanical actuator & anchor overlays rendered in `Simulate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveOverlayKind {
    /// Active rotary motor torque arc + axial spindle line.
    RotaryMotor,
    /// Active linear prismatic thrust actuator arrow.
    LinearActuator,
    /// Anchored housing / fixed part marker (all atoms locked).
    AnchorPin,
    /// Element-selective carbon-skeleton anchor marker (C locked, surface H mobile).
    CarbonLockAnchor,
}

/// 3D torque/thrust directional or anchor indicator rendered on parts in `Simulate`.
#[derive(Debug, Clone, Copy)]
pub struct JointDriveOverlay {
    /// World-space joint or anchor origin (Ångströms).
    pub origin: Vec3,
    /// Unit joint or anchor axis direction.
    pub dir: Vec3,
    /// Visual ring/arrow scale radius (Ångströms).
    pub radius: f32,
    /// Overlay kind (`RotaryMotor`, `LinearActuator`, `AnchorPin`, `CarbonLockAnchor`).
    pub kind: DriveOverlayKind,
    /// Sign of active drive torque/velocity (`+1.0` or `-1.0`).
    pub direction_sign: f32,
    /// Normalized effort intensity `[0.0, 1.0]` modulating accent brightness.
    pub intensity: f32,
}

/// Active interactive 3D Part Transform Gizmo or Freehand / Box-Fill Authoring mode in the viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TransformGizmoMode {
    /// Transform gizmo hidden (standard orbit/pan/pick).
    #[default]
    Off,
    /// Interactive X/Y/Z axis translation arrows (`W`).
    Translate,
    /// Interactive X/Y/Z orthogonal rotation rings (`E`).
    Rotate,
    /// Interactive live-FIRE local-patch atomic sculpting (`S`).
    Sculpt,
    /// Freehand 3D atom & bond placement with ghost valence snapping (`A`).
    Draw,
    /// Interactive 3D wireframe Box / Cylinder / Sphere crystal fill & carve (`B`).
    ShapeFill,
    /// 2D drag marquee / box atom selection (`Q`).
    BoxSelect,
}

/// Cardinal world axis handle of the 3D Part Transform Gizmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformGizmoAxis {
    /// World `+X` axis (red).
    X,
    /// World `+Y` axis (green).
    Y,
    /// World `+Z` axis (blue).
    Z,
}

impl TransformGizmoAxis {
    /// All three cardinal axes.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// Unit world-space axis vector.
    #[must_use]
    pub const fn unit_dir(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    /// Short axis label (`"X"`, `"Y"`, `"Z"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

/// 3D interactive Part Transform Gizmo rendered around the selected part's centroid.
#[derive(Debug, Clone, Copy)]
pub struct TransformGizmoOverlay {
    /// World-space gizmo origin (centroid of the selected part in Ångströms).
    pub origin: Vec3,
    /// Handle length / ring radius scale in Ångströms.
    pub scale: f32,
    /// Active gizmo handle style (`Translate` or `Rotate`).
    pub mode: TransformGizmoMode,
    /// Currently hovered or actively dragged axis handle, highlighted in bright gold.
    pub active_axis: Option<TransformGizmoAxis>,
}

/// 3D 5-axis tooltip approach cone and 300 K thermal jitter sphere rendered on the active
/// target site in `Place` mode.
#[derive(Debug, Clone, Copy)]
pub struct ApproachConeOverlay {
    /// World-space target surface site coordinates (Ångströms).
    pub site_pos: Vec3,
    /// Unit outward approach vector pointing from the surface site toward the manipulator shank.
    pub approach_dir: Vec3,
    /// Half-angle of the tooltip steric cone in radians (e.g. `27°` for `DCB6Ge`, `16°` for H-Abstraction).
    pub half_angle_rad: f32,
    /// Standoff distance from target atom to reactive tip apex (Ångströms).
    pub standoff_a: f32,
    /// Accessibility status (`Clear` emerald, `Tight` amber, `Blocked` crimson).
    pub status: eutactic_core::DfmSiteStatus,
    /// 300 K 3D RMS thermal jitter radius in Ångströms (`0.15 Å` stiff 12 nm hexapod vs `2.3 Å` degraded arm).
    pub jitter_radius_a: f32,
}

/// Live 3D closest-atom clearance beam drawn between the selected/dragged part and its nearest neighbor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestPairOverlay {
    /// World-space position of the closest atom on the selected/moving part (`Å`).
    pub pos_a: Vec3,
    /// World-space position of the closest atom on the neighboring part (`Å`).
    pub pos_b: Vec3,
    /// Exact center-to-center distance (`Å`) used for semantic color coding.
    pub distance_a: f32,
}

/// Live 3D wireframe preview of the active Surface Chemistry / Heteroatomic Doping zone boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemistryZoneOverlay {
    /// World-space center of the selected part (`Å`).
    pub origin: Vec3,
    /// Radial boundary (`Å`) for cylindrical zones (`Inner Bore ≤ R` or `Outer Rim ≥ R`), or outer
    /// ring radius for planar Z-cap previews.
    pub radius_a: f32,
    /// Axial half-span (`Å`) of the selected part for cylindrical preview rings.
    pub half_height_a: f32,
    /// Local Z threshold (`Å`) relative to `origin.z` for `Top Cap` / `Bottom Cap` previews.
    pub plane_z_a: f32,
    /// `true` = horizontal Z-cap plane preview, `false` = cylindrical radial boundary preview.
    pub is_planar: bool,
    /// `true` = outer rim (`≥ R`, warm amber), `false` = inner bore (`≤ R`, emerald).
    pub is_outer: bool,
}

/// Curved-surface anchor of the atom currently hovered by Freehand Draw (`A`), enabling
/// render-style-aware analytical reticles that hug the exact rendered sphere surface in
/// `SpaceFilling`, `BallAndStick`, and `CovalentLattice` modes without sinking into vdW domes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreehandAtomAnchor {
    /// World-space center of the hovered atom (`Å`).
    pub center: Vec3,
    /// Element of the hovered atom (sets exact rendered vdW / display radius).
    pub element: Element,
    /// Unit outward surface/bond direction pointing away from bonded neighbors.
    pub outward_dir: Vec3,
}

/// Live 3D ghost preview for the Freehand Atom & Bond Draw tool (`A`).
#[derive(Debug, Clone, Default)]
pub struct FreehandGhostOverlay {
    /// Candidate ghost atom spheres: `(world_pos, element, is_primary_target)`.
    pub ghost_atoms: Vec<(Vec3, Element, bool)>,
    /// Candidate ghost bond struts: `(from_world, to_world, is_primary_target)`.
    pub ghost_bonds: Vec<(Vec3, Vec3, bool)>,
    /// Curved-surface anchor of the atom being grown or substituted (used to hug vdW spheres).
    pub hovered_anchor: Option<FreehandAtomAnchor>,
    /// Optional hovered atom anchor highlighted with a crimson target reticle when Erase mode is active.
    pub erase_target: Option<FreehandAtomAnchor>,
}

/// Interactive drag handle on the 3D Box / Cylinder / Sphere reference wireframe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShapeFillHandle {
    /// Center translation sphere handle.
    Center,
    /// `+X` face / radius pull handle.
    PosX,
    /// `-X` face / radius pull handle.
    NegX,
    /// `+Y` face / radius pull handle.
    PosY,
    /// `-Y` face / radius pull handle.
    NegY,
    /// `+Z` top face pull handle.
    PosZ,
    /// `-Z` bottom face pull handle.
    NegZ,
}

impl ShapeFillHandle {
    /// All 7 interactive shape handles in hit-test order.
    pub const ALL: [Self; 7] = [
        Self::Center,
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// World-space position of this handle on `overlay`.
    #[must_use]
    pub fn world_pos(self, overlay: &ShapeFillOverlay) -> Vec3 {
        let c = overlay.center;
        let h = overlay.half_extents;
        let rx = match overlay.kind {
            eutactic_cad::ShapeFillKind::Box => h.x,
            eutactic_cad::ShapeFillKind::Cylinder => h.x.max(h.y),
            eutactic_cad::ShapeFillKind::Sphere => h.x.max(h.y).max(h.z),
        };
        let ry = match overlay.kind {
            eutactic_cad::ShapeFillKind::Box => h.y,
            eutactic_cad::ShapeFillKind::Cylinder => h.x.max(h.y),
            eutactic_cad::ShapeFillKind::Sphere => h.x.max(h.y).max(h.z),
        };
        let rz = match overlay.kind {
            eutactic_cad::ShapeFillKind::Box | eutactic_cad::ShapeFillKind::Cylinder => h.z,
            eutactic_cad::ShapeFillKind::Sphere => h.x.max(h.y).max(h.z),
        };
        match self {
            Self::Center => c,
            Self::PosX => c + Vec3::new(rx, 0.0, 0.0),
            Self::NegX => c + Vec3::new(-rx, 0.0, 0.0),
            Self::PosY => c + Vec3::new(0.0, ry, 0.0),
            Self::NegY => c + Vec3::new(0.0, -ry, 0.0),
            Self::PosZ => c + Vec3::new(0.0, 0.0, rz),
            Self::NegZ => c + Vec3::new(0.0, 0.0, -rz),
        }
    }

    /// Outward axis unit vector for face handles (`None` for [`Self::Center`]).
    #[must_use]
    pub const fn outward_dir(self) -> Option<Vec3> {
        match self {
            Self::Center => None,
            Self::PosX => Some(Vec3::X),
            Self::NegX => Some(Vec3::NEG_X),
            Self::PosY => Some(Vec3::Y),
            Self::NegY => Some(Vec3::NEG_Y),
            Self::PosZ => Some(Vec3::Z),
            Self::NegZ => Some(Vec3::NEG_Z),
        }
    }

    /// Plain-language handle label for HUD readouts.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Center => "Move",
            Self::PosX => "+X Face",
            Self::NegX => "-X Face",
            Self::PosY => "+Y Face",
            Self::NegY => "-Y Face",
            Self::PosZ => "+Z Top",
            Self::NegZ => "-Z Base",
        }
    }
}

/// Live 3D wireframe preview of the interactive Box / Cylinder / Sphere crystal fill or carve volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeFillOverlay {
    /// Geometric shape primitive (`Box`, `Cylinder`, or `Sphere`).
    pub kind: eutactic_cad::ShapeFillKind,
    /// Fill or carve mode (`SolidCrystal`, `HollowShell`, or `CarveFromSelected`).
    pub mode: eutactic_cad::ShapeFillMode,
    /// World-space shape center (`Å`).
    pub center: Vec3,
    /// Positive half-extents `[hx, hy, hz]` (`Å`).
    pub half_extents: Vec3,
    /// Wall thickness (`Å`) rendered as an inner analytical cavity wireframe in `HollowShell` mode.
    pub wall_thickness_a: f32,
    /// Currently hovered or actively dragged handle.
    pub active_handle: Option<ShapeFillHandle>,
}

/// Borrowed per-atom diagnostics uploaded alongside an [`Assembly`] for active lens coloring.
#[derive(Clone, Copy)]
pub struct SceneDiagnostics<'a> {
    /// Atomic DRC findings & inter-part clearance map.
    pub drc: &'a DrcReport,
    /// Optional Atomic DFM 5-axis tooltip reachability report.
    pub dfm: Option<&'a DfmReport>,
    /// Optional per-atom M5b multiscale sub-box boundary role assignments.
    pub subbox_roles: Option<&'a [SubboxRole]>,
    /// Optional per-frame dynamically inferred covalent bonds (replaces static bonds when active).
    pub dynamic_bonds: Option<&'a [DynamicBond]>,
    /// Sorted list of newly formed `(a, b)` covalent bonds vs. trajectory frame 0 (highlighted emerald).
    pub formed_bonds: Option<&'a [(usize, usize)]>,
    /// Sorted list of broken `(a, b)` covalent bonds vs. trajectory frame 0 (highlighted crimson-amber).
    pub broken_bonds: Option<&'a [(usize, usize)]>,
    /// Active 3D joint drive / torque arrows for `Simulate` mode.
    pub joint_drives: &'a [JointDriveOverlay],
    /// Optional 3D 5-axis tooltip approach cone & 300 K thermal jitter sphere for `Place` mode.
    pub approach_cone: Option<ApproachConeOverlay>,
    /// Optional interactive 3D Part Transform Gizmo (`Translate` / `Rotate`) for the selected part.
    pub transform_gizmo: Option<TransformGizmoOverlay>,
    /// Optional live 3D boundary wireframe for the Surface Chemistry & Doping zone editor.
    pub chemistry_zone: Option<ChemistryZoneOverlay>,
    /// Optional live 3D closest-pair clearance beam while the Transform Gizmo is active.
    pub closest_pair: Option<ClosestPairOverlay>,
    /// Optional live 3D ghost atom/bond preview while Freehand Draw (`A`) is active.
    pub freehand_ghost: Option<&'a FreehandGhostOverlay>,
    /// Optional live 3D wireframe box/cylinder/sphere preview while Box Fill (`B`) is active.
    pub shape_fill: Option<&'a ShapeFillOverlay>,
    /// Per-atom strain energy (`eV/atom`).
    pub per_atom_strain: &'a [f32],
    /// Per-atom net force magnitude (`eV/Å`).
    pub per_atom_force: &'a [f32],
    /// Per-atom displacement (`Å`) from the active LAMMPS/SAMSON relaxed round-trip report.
    pub per_atom_drift_a: &'a [f32],
    /// Per-atom partial electrostatic charge (`e`) from the active polar surface charge model.
    pub per_atom_charge_e: &'a [f32],
    /// Monotonic revision bumped only when rest atom coordinates or topology change, so
    /// selection/lens/gizmo/overlay re-uploads reuse baked cavity AO without rebuilding the spatial hash.
    pub geometry_rev: u64,
    /// When `true` (e.g. during live trajectory playback), reuse cached cavity AO and
    /// bulk-interior occlusion tags even across coordinate frame steps.
    pub reuse_cached_ao: bool,
}

/// Per-frame viewport shading and cutaway configuration.
#[derive(Debug, Clone, Copy)]
pub struct ViewportSettings {
    /// Active diagnostic color lens.
    pub lens: ViewportLens,
    /// Active atomic geometry representation style.
    pub render_style: RenderStyle,
    /// Currently selected atom index for highlight halo.
    pub selected_atom: Option<usize>,
    /// Up to 4 ordered atom indices highlighted for the 3D distance/angle/dihedral caliper.
    pub caliper_atoms: [Option<usize>; 4],
    /// Normalized X upper clip fraction `[0.05, 1.0]`.
    pub slice_x: f32,
    /// Normalized Y upper clip fraction `[0.05, 1.0]`.
    pub slice_y: f32,
    /// Normalized Z upper clip fraction `[0.05, 1.0]`.
    pub slice_z: f32,
    /// When `true`, cutaway planes slice only stationary housing parts (`part.frozen`),
    /// leaving internal rotors, shafts, and telescoping pistons intact.
    pub cut_housing_only: bool,
    /// Hide surface hydrogen passivants to reveal underlying crystal facets and heteroatom skeletons.
    pub hide_hydrogens: bool,
    /// Dark vs. light viewport backdrop.
    pub is_dark: bool,
    /// Optional theme-derived linear clear color overriding the default Lattice optical bench.
    pub clear_color: Option<wgpu::Color>,
    /// Active theme sRGB `[r, g, b]` selection rim highlight color for 3D atoms.
    pub selection_accent: [f32; 3],
    /// Optional `part_id` rendered with a subtle edge-only Fresnel silhouette rim in 3D
    /// (zero buffer rebuild; used for active part selection and right-click context menus).
    pub highlighted_part: Option<u16>,
    /// Whether covalent bond cylinders are drawn (automatically disabled in Space-Filling or >150k atoms).
    pub show_bonds: bool,
    /// Active kinematic mate index highlighted by the 3D axis gizmo overlay.
    pub active_mate_idx: usize,
    /// Whether the 3D kinematic mate axis gizmo overlay is currently visible.
    pub show_mate_gizmo: bool,
    /// Whether the 3D cutaway plane boundary frame renders while a slice plane is active.
    pub show_cutaway_frame: bool,
    /// Live viewport overlay: highlight inter-part bearing interface atoms `< 4.0 Å`
    /// (emerald `3.2–3.8 Å`, amber `2.6–3.2 Å`, crimson `< 2.6 Å`).
    pub overlay_bearing_clearance: bool,
    /// Live viewport overlay: render 3D directional torque/thrust arrows on driven joints in `Simulate`.
    pub overlay_joint_drives: bool,
    /// Live viewport overlay: highlight newly formed/broken covalent bonds during `Place` and `Factory`.
    pub overlay_reactive_events: bool,
    /// Opt-in `Studio` lighting mode adding directional analytical PCF cast shadows + studio
    /// hemisphere fill (zero extra draw calls when `false` in `Interactive` default).
    pub studio_shadows: bool,
    /// Opt-in live interactive WGSL path-traced viewport: renders fast impostors while orbiting
    /// and automatically refines to denoised multi-bounce studio GI ~90 ms after release.
    pub live_pathtrace: bool,
    /// Neural WGSL path-tracer denoiser mode (`Off` yields raw unbiased Monte Carlo output).
    pub pathtrace_denoiser: crate::pathtracer_denoiser::DenoiserMode,
    /// Ambient-occlusion shading mode (`Neural` = live GPU 64³ multi-scale cavity AO,
    /// `ClassicCpu` = legacy static CPU bake, `Off` = flat unoccluded).
    pub cavity_ao: crate::cavity_ao::CavityAoMode,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            lens: ViewportLens::ElementCpk,
            render_style: RenderStyle::SpaceFilling,
            selected_atom: None,
            caliper_atoms: [None; 4],
            slice_x: 1.0,
            slice_y: 1.0,
            slice_z: 1.0,
            cut_housing_only: false,
            hide_hydrogens: false,
            is_dark: true,
            clear_color: None,
            selection_accent: [0.22, 0.78, 0.83],
            highlighted_part: None,
            show_bonds: true,
            active_mate_idx: 0,
            show_mate_gizmo: false,
            show_cutaway_frame: true,
            overlay_bearing_clearance: false,
            overlay_joint_drives: true,
            overlay_reactive_events: true,
            studio_shadows: false,
            live_pathtrace: false,
            pathtrace_denoiser: if cfg!(feature = "bundled-denoiser") {
                crate::pathtracer_denoiser::DenoiserMode::Neural
            } else {
                crate::pathtracer_denoiser::DenoiserMode::Off
            },
            cavity_ao: if cfg!(feature = "bundled-cavity-ao") {
                crate::cavity_ao::CavityAoMode::Neural
            } else {
                crate::cavity_ao::CavityAoMode::ClassicCpu
            },
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view: [[f32; 4]; 4],
    inv_view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    light_view: [[f32; 4]; 4],
    light_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    light_dir: [f32; 4],
    params: [f32; 4],
    selection_accent: [f32; 4],
    studio_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuAtom {
    pos_radius: [f32; 4],
    color_ao: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuBond {
    a_pos: [f32; 4],
    b_pos: [f32; 4],
    color: [f32; 4],
    part_ids: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuGizmoArc {
    center_major_r: [f32; 4],
    axis_minor_r: [f32; 4],
    mid_dir_half_angle: [f32; 4],
    color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Uniforms>() == 560);
const _: () = assert!(std::mem::size_of::<GpuAtom>() == 48);
const _: () = assert!(std::mem::size_of::<GpuBond>() == 64);
const _: () = assert!(std::mem::size_of::<GpuGizmoArc>() == 64);

const WORLD_OVERLAY_PART: u32 = u32::MAX;
const BOND_SHAPE_CONE: u32 = 1;
const BOND_SHAPE_CAPSULE: u32 = 2;
const STUDIO_SHADOW_MAP_SIZE: u32 = 2048;

fn compute_studio_light_matrices(
    scene_bounds: Option<Aabb>,
    world_light_dir: Vec3,
) -> (glam::Mat4, glam::Mat4, glam::Mat4) {
    let (center, radius) = match scene_bounds {
        Some(bb) => {
            let c = bb.center();
            let half = bb.size() * 0.5;
            let r = (half.length() as f32 + 6.0).max(12.0);
            (Vec3::new(c.x as f32, c.y as f32, c.z as f32), r)
        }
        None => (Vec3::ZERO, 40.0),
    };
    let light_dir = world_light_dir.normalize_or(Vec3::Z);
    let up = if light_dir.z.abs() > 0.92 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let eye = center + light_dir * (radius * 2.2);
    let light_view = glam::Mat4::look_at_rh(eye, center, up);
    let extent = radius * 1.15;
    let near = 0.5_f32;
    let far = radius * 4.6;
    let light_proj = glam::Mat4::orthographic_rh(-extent, extent, -extent, extent, near, far);
    (light_view, light_proj, light_proj * light_view)
}
const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RenderStateKey {
    width: u32,
    height: u32,
    upload_rev: u64,
    cam_bits: [u32; 7],
    settings_bits: [u32; 8],
}

impl RenderStateKey {
    fn from_state(
        width: u32,
        height: u32,
        upload_rev: u64,
        camera: &OrbitCamera,
        settings: ViewportSettings,
    ) -> Self {
        let overlay_mask = u32::from(settings.overlay_bearing_clearance)
            | (u32::from(settings.overlay_joint_drives) << 1)
            | (u32::from(settings.overlay_reactive_events) << 2)
            | (u32::from(settings.studio_shadows) << 3)
            | (u32::from(settings.live_pathtrace) << 4)
            | (u32::from(
                settings.pathtrace_denoiser == crate::pathtracer_denoiser::DenoiserMode::Neural,
            ) << 5)
            | ((settings.cavity_ao.index() as u32) << 6);
        Self {
            width,
            height,
            upload_rev,
            cam_bits: [
                camera.target.x.to_bits(),
                camera.target.y.to_bits(),
                camera.target.z.to_bits(),
                camera.yaw.to_bits(),
                camera.pitch.to_bits(),
                camera.distance.to_bits(),
                camera.fov_y.to_bits(),
            ],
            settings_bits: [
                settings.render_style as u32,
                u32::from(settings.is_dark),
                u32::from(settings.cut_housing_only),
                settings.slice_x.to_bits(),
                settings.slice_y.to_bits(),
                settings.slice_z.to_bits(),
                overlay_mask,
                settings.highlighted_part.map_or(u32::MAX, u32::from),
            ],
        }
    }
}

/// Shared-device `wgpu 31` analytical impostor renderer writing straight into a `foreign_viewport`.
pub struct AtomicRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    width: u32,
    height: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    uniform_buf: wgpu::Buffer,
    atom_buf: wgpu::Buffer,
    atom_capacity: usize,
    atom_count: u32,
    /// Number of exposed surface / highlighted atoms packed at the front of `atom_buf`.
    /// When rendering unclipped `Space-Filling` frames, only `0..surface_atom_count` are drawn.
    surface_atom_count: u32,
    bond_buf: wgpu::Buffer,
    bond_capacity: usize,
    bond_count: u32,
    gizmo_arc_buf: wgpu::Buffer,
    gizmo_arc_capacity: usize,
    gizmo_arc_count: u32,
    part_transform_buf: wgpu::Buffer,
    part_transform_capacity: usize,
    cached_part_transforms: Vec<[[f32; 4]; 4]>,
    cached_part_ids: Vec<u16>,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_bind_group_layout: wgpu::BindGroupLayout,
    shadow_bind_group: wgpu::BindGroup,
    cavity_ao: crate::cavity_ao::CavityAoGpu,
    atom_pipeline: wgpu::RenderPipeline,
    bond_pipeline: wgpu::RenderPipeline,
    gizmo_arc_pipeline: wgpu::RenderPipeline,
    atom_shadow_pipeline: wgpu::RenderPipeline,
    bond_shadow_pipeline: wgpu::RenderPipeline,
    pathtracer: Option<crate::pathtracer::StudioPathTracer>,
    live_pt_idle_since: Option<web_time::Instant>,
    live_pt_spp_done: u32,
    live_pt_scene_key: u64,
    /// Interactive orbit camera.
    pub camera: OrbitCamera,
    scene_bounds: Option<Aabb>,
    cached_positions: Vec<Vec3>,
    cached_radii: Vec<f32>,
    cached_cut_exempt: Vec<bool>,
    cached_gpu_atoms: Vec<GpuAtom>,
    atom_to_gpu_slot: Vec<usize>,
    cached_bond_slots: Vec<(usize, usize, GpuBond)>,
    sculpt_patch_mark: Vec<u32>,
    sculpt_patch_epoch: u32,
    cached_ao: Vec<f32>,
    cached_bulk_interior: Vec<bool>,
    cached_ao_key: Option<(u64, usize, bool, bool, Vec<bool>)>,
    /// Start index of the live growing workpiece tail inside `atom_buf` during M12 Factory mode.
    factory_static_surface_len: Option<usize>,
    /// Pre-allocated tail slot capacity for the growing workpiece inside `atom_buf`.
    factory_wp_slot_cap: usize,
    /// Number of workpiece atoms written in the previous Factory patch (used to zero shrunk slots).
    factory_prev_wp_len: usize,
    /// Number of static workstation atoms in `cached_positions`/`cached_radii` for picking.
    factory_base_atom_count: usize,
    /// Start index in `atom_buf` of the live working-fluid site tail (Phase 4).
    fluid_tail_offset: u32,
    /// Pre-allocated tail capacity in `atom_buf` for live fluid sites.
    fluid_tail_cap: usize,
    /// Number of active live fluid interaction spheres currently uploaded.
    fluid_site_count: u32,
    /// CPU copy of active live working-fluid spheres so the WGSL path tracer includes gas molecules.
    cached_fluid_atoms: Vec<GpuAtom>,
    /// Reusable offscreen color/depth target when capturing `Studio`/`Interactive` frames at a
    /// resolution different from the live `foreign_viewport` surface.
    capture_target: Option<(
        u32,
        u32,
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::TextureView,
    )>,
    upload_rev: u64,
    last_render_key: Option<RenderStateKey>,
}

impl AtomicRenderer {
    /// Creates a new analytical impostor renderer attached to `lumina-ui`'s shared `wgpu` device.
    #[must_use]
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(64);
        let h = height.max(64);
        let (color_texture, color_view, depth_view) = create_targets(&device, w, h);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eutactic-impostors-wgsl"),
            source: wgpu::ShaderSource::Wgsl(IMPOSTOR_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eutactic-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shadow_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("eutactic-shadow-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eutactic-pl"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&shadow_bind_group_layout)],
            immediate_size: 0,
        });

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("eutactic-shadow-pl"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let atom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eutactic-atom-impostor"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_atom"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_atom"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let bond_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eutactic-bond-impostor"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let gizmo_arc_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eutactic-gizmo-arc-impostor"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_gizmo_arc"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_gizmo_arc"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let atom_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eutactic-atom-shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_atom_shadow"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_atom_shadow"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let bond_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eutactic-bond-shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond_shadow"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond_shadow"),
                targets: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eutactic-studio-shadow-map"),
            size: wgpu::Extent3d {
                width: STUDIO_SHADOW_MAP_SIZE,
                height: STUDIO_SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eutactic-studio-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let atom_capacity = 16_384;
        let atom_buf = create_storage_buf(
            &device,
            "eutactic-atoms",
            atom_capacity,
            std::mem::size_of::<GpuAtom>(),
        );
        let bond_capacity = 32_768;
        let bond_buf = create_storage_buf(
            &device,
            "eutactic-bonds",
            bond_capacity,
            std::mem::size_of::<GpuBond>(),
        );
        let gizmo_arc_capacity = 256;
        let gizmo_arc_buf = create_storage_buf(
            &device,
            "eutactic-gizmo-arcs",
            gizmo_arc_capacity,
            std::mem::size_of::<GpuGizmoArc>(),
        );
        let part_transform_capacity = 64;
        let part_transform_buf = create_storage_buf(
            &device,
            "eutactic-part-transforms",
            part_transform_capacity,
            std::mem::size_of::<[[f32; 4]; 4]>(),
        );
        let init_tfs = vec![IDENTITY_MAT4; part_transform_capacity];
        queue.write_buffer(&part_transform_buf, 0, bytemuck::cast_slice(&init_tfs));

        let cavity_ao = crate::cavity_ao::CavityAoGpu::new(
            &device,
            &queue,
            atom_capacity,
            &atom_buf,
            &part_transform_buf,
        );
        let shadow_bind_group = create_shadow_bind_group(
            &device,
            &shadow_bind_group_layout,
            &shadow_view,
            &shadow_sampler,
            &cavity_ao,
        );

        let bind_group = create_bind_group(
            &device,
            &bind_group_layout,
            &uniform_buf,
            &atom_buf,
            &bond_buf,
            &part_transform_buf,
            &gizmo_arc_buf,
        );

        Self {
            device,
            queue,
            width: w,
            height: h,
            color_texture,
            color_view,
            depth_view,
            uniform_buf,
            atom_buf,
            atom_capacity,
            atom_count: 0,
            surface_atom_count: 0,
            bond_buf,
            bond_capacity,
            bond_count: 0,
            gizmo_arc_buf,
            gizmo_arc_capacity,
            gizmo_arc_count: 0,
            part_transform_buf,
            part_transform_capacity,
            cached_part_transforms: init_tfs,
            cached_part_ids: Vec::new(),
            bind_group_layout,
            bind_group,
            shadow_view,
            shadow_sampler,
            shadow_bind_group_layout,
            shadow_bind_group,
            cavity_ao,
            atom_pipeline,
            bond_pipeline,
            gizmo_arc_pipeline,
            atom_shadow_pipeline,
            bond_shadow_pipeline,
            pathtracer: None,
            live_pt_idle_since: None,
            live_pt_spp_done: 0,
            live_pt_scene_key: 0,
            camera: OrbitCamera::default(),
            scene_bounds: None,
            cached_positions: Vec::new(),
            cached_radii: Vec::new(),
            cached_cut_exempt: Vec::new(),
            cached_gpu_atoms: Vec::new(),
            atom_to_gpu_slot: Vec::new(),
            cached_bond_slots: Vec::new(),
            sculpt_patch_mark: Vec::new(),
            sculpt_patch_epoch: 0,
            cached_ao: Vec::new(),
            cached_bulk_interior: Vec::new(),
            cached_ao_key: None,
            factory_static_surface_len: None,
            factory_wp_slot_cap: 0,
            factory_prev_wp_len: 0,
            factory_base_atom_count: 0,
            fluid_tail_offset: 0,
            fluid_tail_cap: 0,
            fluid_site_count: 0,
            cached_fluid_atoms: Vec::new(),
            capture_target: None,
            upload_rev: 0,
            last_render_key: None,
        }
    }

    /// Returns a cloned handle to the color target view for `foreign_viewport` registration.
    #[must_use]
    pub fn color_view(&self) -> wgpu::TextureView {
        self.color_view.clone()
    }

    /// Replaces the active neural cavity-AO weight pack (e.g. from `--cavity-ao-weights`).
    pub fn set_cavity_ao_weights(&mut self, weights: Option<crate::cavity_ao::CavityAoWeights>) {
        self.cavity_ao.set_weights(weights);
        self.last_render_key = None;
    }

    /// Returns whether validated neural cavity-AO weights are loaded on the GPU.
    #[must_use]
    pub const fn has_cavity_ao_weights(&self) -> bool {
        self.cavity_ao.has_weights()
    }

    /// Resizes offscreen targets when the viewport pane changes size, returning the new view if resized.
    pub fn resize(&mut self, width: u32, height: u32) -> Option<wgpu::TextureView> {
        let w = width.clamp(64, 4096);
        let h = height.clamp(64, 4096);
        if w == self.width && h == self.height {
            return None;
        }
        self.width = w;
        self.height = h;
        let (ct, cv, dv) = create_targets(&self.device, w, h);
        self.color_texture = ct;
        self.color_view = cv;
        self.depth_view = dv;
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
        Some(self.color_view.clone())
    }

    /// Uploads posed atom & bond impostors to GPU storage buffers.
    pub fn upload_assembly(
        &mut self,
        assembly: &Assembly,
        diag: SceneDiagnostics<'_>,
        settings: ViewportSettings,
        refit_camera: bool,
    ) {
        let drc = diag.drc;
        let dfm = diag.dfm;
        let per_atom_strain = diag.per_atom_strain;
        let per_atom_force = diag.per_atom_force;
        self.factory_static_surface_len = None;
        self.factory_wp_slot_cap = 0;
        self.factory_prev_wp_len = 0;
        self.factory_base_atom_count = 0;
        // Upload rest coordinates into `atom_buf` and express kinematic mates via GPU
        // `part_transforms` so scrubbing mates takes `< 5 µs` with zero buffer rebuilds or
        // double-transforms when entering `Simulate`.
        let rest_positions: Vec<DVec3> = assembly
            .atoms
            .iter()
            .map(eutactic_core::Atom::position)
            .collect();
        let mate_rigid_tfs = assembly.part_rigid_transforms();
        let n = assembly.atoms.len();
        self.scene_bounds = assembly.posed_bounds();
        if let Some(bb) = self.scene_bounds {
            self.camera.set_scene_bounds(bb);
            if refit_camera {
                self.camera.fit_bounds(bb);
            }
        }

        // Precompute per-atom DRC severity map for fast O(1) coloring.
        let mut atom_drc_level = vec![0u8; n];
        for f in &drc.findings {
            let lvl = match f.severity {
                DrcSeverity::Error => 2,
                DrcSeverity::Warning => 1,
                DrcSeverity::Advisory => 0,
            };
            if let Some(s) = atom_drc_level.get_mut(f.primary_atom) {
                *s = (*s).max(lvl);
            }
            if let Some(sec) = f.secondary_atom
                && let Some(s) = atom_drc_level.get_mut(sec)
            {
                *s = (*s).max(lvl);
            }
        }

        let mut visible_parts = vec![true; assembly.parts.len().max(1)];
        let mut frozen_parts = vec![false; assembly.parts.len().max(1)];
        let mut any_frozen_part = false;
        for part in &assembly.parts {
            if let Some(slot) = visible_parts.get_mut(usize::from(part.id)) {
                *slot = part.visible;
            }
            if let Some(slot) = frozen_parts.get_mut(usize::from(part.id)) {
                *slot = part.frozen;
                any_frozen_part |= part.frozen;
            }
        }

        // Fast spatial-hash baked per-atom cavity Ambient Occlusion + bulk-interior occlusion tags.
        // When Live GPU Neural Cavity AO (or Off) is active, skip the 5.6 Å CPU AO bake completely
        // and only run the ~15× faster 2.25 Å bulk-interior seal check in Space-Filling mode.
        let needs_classic_ao = settings.cavity_ao.effective(self.cavity_ao.has_weights())
            == crate::cavity_ao::CavityAoMode::ClassicCpu;
        let ao_key = (
            diag.geometry_rev,
            n,
            settings.hide_hydrogens,
            needs_classic_ao,
            visible_parts.clone(),
        );
        let can_reuse_ao = self.cached_ao.len() == n
            && self.cached_bulk_interior.len() == n
            && (self.cached_ao_key.as_ref() == Some(&ao_key)
                || (diag.reuse_cached_ao
                    && self.cached_ao_key.as_ref().is_some_and(|k| {
                        k.1 == n
                            && k.2 == settings.hide_hydrogens
                            && k.3 == needs_classic_ao
                            && k.4 == visible_parts
                    })));
        if !can_reuse_ao {
            let (ao_vals, interior_flags) = if needs_classic_ao {
                compute_baked_cavity_ao_and_interior(
                    assembly,
                    &rest_positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                )
            } else {
                let interior = compute_bulk_interior_only(
                    assembly,
                    &rest_positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                );
                (vec![1.0_f32; n], interior)
            };
            self.cached_ao = ao_vals;
            self.cached_bulk_interior = interior_flags;
            self.cached_ao_key = Some(ao_key);
        }
        let ao_values = &self.cached_ao;
        let bulk_interior = &self.cached_bulk_interior;

        let mut reactive_atom_mark = vec![false; n];
        if settings.overlay_reactive_events {
            if let Some(formed) = diag.formed_bonds {
                for &(a, b) in formed {
                    if let Some(s) = reactive_atom_mark.get_mut(a) {
                        *s = true;
                    }
                    if let Some(s) = reactive_atom_mark.get_mut(b) {
                        *s = true;
                    }
                }
            }
            if let Some(broken) = diag.broken_bonds {
                for &(a, b) in broken {
                    if let Some(s) = reactive_atom_mark.get_mut(a) {
                        *s = true;
                    }
                    if let Some(s) = reactive_atom_mark.get_mut(b) {
                        *s = true;
                    }
                }
            }
        }

        let mut surface_atoms = Vec::with_capacity(n);
        let mut surface_indices = Vec::with_capacity(n);
        let mut interior_atoms = Vec::new();
        let mut interior_indices = Vec::new();
        self.cached_positions.clear();
        self.cached_positions.reserve(n);
        self.cached_radii.clear();
        self.cached_radii.reserve(n);
        self.cached_cut_exempt.clear();
        self.cached_cut_exempt.reserve(n);
        self.cached_part_ids.clear();
        self.cached_part_ids.reserve(n);
        self.cached_bond_slots.clear();

        for (idx, (atom, pos)) in assembly.atoms.iter().zip(rest_positions.iter()).enumerate() {
            let p3 = Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32);
            let is_vis = visible_parts
                .get(usize::from(atom.part_id))
                .copied()
                .unwrap_or(true)
                && !(settings.hide_hydrogens && atom.element == Element::H);
            let radius = if is_vis {
                match settings.render_style {
                    RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                    RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                    RenderStyle::CovalentLattice => 0.21,
                }
            } else {
                0.0
            };

            self.cached_positions.push(p3);
            self.cached_radii.push(radius);
            self.cached_part_ids.push(atom.part_id);

            let drc_lvl = atom_drc_level.get(idx).copied().unwrap_or(0);
            let clearance = drc
                .per_atom_clearance_angstrom
                .get(idx)
                .copied()
                .unwrap_or(f32::INFINITY);

            let strain_ev = per_atom_strain.get(idx).copied().unwrap_or(0.0);
            let force_mag = per_atom_force.get(idx).copied().unwrap_or(0.0);

            let dfm_status = dfm
                .and_then(|rep| rep.per_atom_status.get(idx).copied())
                .unwrap_or(DfmSiteStatus::Interior);
            let subbox_role = diag.subbox_roles.and_then(|roles| roles.get(idx).copied());

            let rgb = match settings.lens {
                ViewportLens::ElementCpk => atom.element.cpk_rgb(),
                ViewportLens::Subassembly => part_palette(atom.part_id),
                ViewportLens::ClearanceMap => clearance_color(clearance),
                ViewportLens::AtomicDrc => match drc_lvl {
                    2 => [0.92, 0.24, 0.18],
                    1 => [0.92, 0.68, 0.16],
                    _ => [0.34, 0.35, 0.37],
                },
                ViewportLens::StrainEnergy => heat_ramp((strain_ev / 0.45).clamp(0.0, 1.0)),
                ViewportLens::ResidualForce => heat_ramp((force_mag / 3.0).clamp(0.0, 1.0)),
                ViewportLens::AtomicDfm => match dfm_status {
                    DfmSiteStatus::Clear => [0.18, 0.78, 0.46],
                    DfmSiteStatus::Tight => [0.95, 0.68, 0.15],
                    DfmSiteStatus::Blocked => [0.92, 0.22, 0.18],
                    DfmSiteStatus::Interior => [0.32, 0.34, 0.37],
                },
                ViewportLens::SubboxCoupling => {
                    if atom.flags.contains(AtomFlags::ACTIVE_SITE) {
                        [0.94, 0.24, 0.22]
                    } else {
                        match subbox_role {
                            Some(SubboxRole::SpringCoupled) => [0.94, 0.68, 0.16],
                            Some(SubboxRole::BoundaryFixed) => [0.36, 0.42, 0.54],
                            Some(SubboxRole::CapHydrogen) => [0.46, 0.84, 0.72],
                            Some(SubboxRole::Active) | None => atom.element.cpk_rgb(),
                        }
                    }
                }
                ViewportLens::RelaxedDrift => {
                    if let Some(&disp_a) = diag.per_atom_drift_a.get(idx) {
                        // 0.00 Å (cool teal-slate) -> 0.25 Å (amber) -> >= 0.55 Å (crimson)
                        let t = (disp_a / 0.55).clamp(0.0, 1.0);
                        heat_ramp(t)
                    } else {
                        [0.34, 0.36, 0.40]
                    }
                }
                ViewportLens::SurfaceCharge => {
                    let q_e = diag.per_atom_charge_e.get(idx).copied().unwrap_or(0.0);
                    surface_charge_color(q_e)
                }
            };

            let drift_a = diag.per_atom_drift_a.get(idx).copied().unwrap_or(0.0);
            let is_caliper = settings.caliper_atoms.contains(&Some(idx));
            let is_reactive_evt = reactive_atom_mark.get(idx).copied().unwrap_or(false);
            let state = if settings.selected_atom == Some(idx) || is_caliper {
                1u32
            } else if (settings.lens == ViewportLens::AtomicDrc && drc_lvl == 2)
                || (settings.lens == ViewportLens::AtomicDfm
                    && dfm_status == DfmSiteStatus::Blocked)
                || (settings.lens == ViewportLens::RelaxedDrift && drift_a >= 0.40)
            {
                2u32
            } else if (settings.lens == ViewportLens::AtomicDrc && drc_lvl == 1)
                || (settings.lens == ViewportLens::AtomicDfm && dfm_status == DfmSiteStatus::Tight)
                || (settings.lens == ViewportLens::RelaxedDrift && drift_a >= 0.18)
            {
                3u32
            } else if is_reactive_evt {
                7u32
            } else if settings.overlay_bearing_clearance && clearance.is_finite() && clearance < 4.0
            {
                if clearance < 2.6 {
                    6u32
                } else if clearance < 3.2 {
                    5u32
                } else {
                    4u32
                }
            } else {
                0u32
            };

            let part_is_housing = if any_frozen_part {
                frozen_parts
                    .get(usize::from(atom.part_id))
                    .copied()
                    .unwrap_or(false)
            } else {
                atom.part_id == 0
            };
            let cut_exempt = u32::from(!part_is_housing);
            self.cached_cut_exempt.push(!part_is_housing);
            let ao = ao_values.get(idx).copied().unwrap_or(1.0);
            let is_interior = bulk_interior.get(idx).copied().unwrap_or(false) && state == 0;

            let gpu_atom = GpuAtom {
                pos_radius: [p3.x, p3.y, p3.z, radius],
                color_ao: [rgb[0], rgb[1], rgb[2], ao],
                flags: [
                    state,
                    cut_exempt,
                    u32::from(is_interior),
                    u32::from(atom.part_id),
                ],
            };
            if is_interior {
                interior_atoms.push(gpu_atom);
                interior_indices.push(idx);
            } else {
                surface_atoms.push(gpu_atom);
                surface_indices.push(idx);
            }
        }

        // Append 3D Freehand Draw ghost preview spheres & Box-Fill handle spheres directly to
        // `surface_atoms` so they are always rendered regardless of Space-Filling interior culling
        // and never pollute `cached_positions` atom indices.
        if let Some(ghost) = diag.freehand_ghost {
            for &(pos, elem, is_primary) in &ghost.ghost_atoms {
                let (vis_pos, rad) = if is_primary {
                    if settings.render_style == RenderStyle::SpaceFilling
                        && let Some(anchor) = ghost.hovered_anchor
                    {
                        let r_hov = rendered_atom_radius(anchor.element, settings.render_style);
                        let axis = anchor.outward_dir.normalize_or(Vec3::Z);
                        let bead_r = (elem.display_radius_angstrom() * 0.95).clamp(0.38, 0.62);
                        (anchor.center + axis * (r_hov + bead_r + 0.22), bead_r)
                    } else {
                        (pos, (elem.display_radius_angstrom() * 0.92).max(0.42))
                    }
                } else {
                    (pos, 0.34)
                };
                let cpk = elem.cpk_rgb();
                let rgb = if is_primary {
                    [
                        cpk[0] * 0.45 + 0.14,
                        cpk[1] * 0.45 + 0.50,
                        cpk[2] * 0.45 + 0.54,
                    ]
                } else {
                    [0.24, 0.78, 0.86]
                };
                surface_atoms.push(GpuAtom {
                    pos_radius: [vis_pos.x, vis_pos.y, vis_pos.z, rad],
                    color_ao: [rgb[0], rgb[1], rgb[2], 1.0],
                    flags: [if is_primary { 1 } else { 7 }, 1, 0, WORLD_OVERLAY_PART],
                });
            }
        }
        if let Some(sf) = diag.shape_fill {
            let max_h = sf.half_extents.max_element().max(3.0);
            let handle_r = (max_h * 0.085).clamp(0.48, 1.35);
            for handle in ShapeFillHandle::ALL {
                let pos = handle.world_pos(sf);
                let is_active = sf.active_handle == Some(handle);
                let rgb = if is_active {
                    [0.98, 0.84, 0.24]
                } else {
                    match handle {
                        ShapeFillHandle::Center => [0.22, 0.86, 0.94],
                        ShapeFillHandle::PosX | ShapeFillHandle::NegX => [0.95, 0.38, 0.34],
                        ShapeFillHandle::PosY | ShapeFillHandle::NegY => [0.28, 0.88, 0.52],
                        ShapeFillHandle::PosZ | ShapeFillHandle::NegZ => [0.34, 0.66, 0.98],
                    }
                };
                surface_atoms.push(GpuAtom {
                    pos_radius: [
                        pos.x,
                        pos.y,
                        pos.z,
                        if is_active { handle_r * 1.28 } else { handle_r },
                    ],
                    color_ao: [rgb[0], rgb[1], rgb[2], 1.0],
                    flags: [if is_active { 1 } else { 0 }, 1, 0, WORLD_OVERLAY_PART],
                });
            }
        }

        let surface_count = surface_atoms.len();
        surface_atoms.extend_from_slice(&interior_atoms);
        let gpu_atoms = surface_atoms;
        self.atom_to_gpu_slot.clear();
        self.atom_to_gpu_slot.resize(n, usize::MAX);
        for (slot, &atom_idx) in surface_indices.iter().enumerate() {
            if let Some(s) = self.atom_to_gpu_slot.get_mut(atom_idx) {
                *s = slot;
            }
        }
        for (offset, &atom_idx) in interior_indices.iter().enumerate() {
            if let Some(s) = self.atom_to_gpu_slot.get_mut(atom_idx) {
                *s = surface_count + offset;
            }
        }
        self.cached_gpu_atoms = gpu_atoms;
        let gpu_atoms = &self.cached_gpu_atoms;

        // Reserve a tail block after solid atoms so live 6-DOF fluid molecules patch in `< 10 µs`
        // without rebuilding solid geometry or recomputing cavity AO.
        const FLUID_SITE_TAIL_CAP: usize = 2_048;
        let needed_atom_cap = gpu_atoms.len() + FLUID_SITE_TAIL_CAP;
        let mut rebind = false;
        if needed_atom_cap > self.atom_capacity {
            self.atom_capacity = needed_atom_cap.next_power_of_two().max(16_384);
            self.atom_buf = create_storage_buf(
                &self.device,
                "eutactic-atoms",
                self.atom_capacity,
                std::mem::size_of::<GpuAtom>(),
            );
            rebind = true;
        }
        if !gpu_atoms.is_empty() {
            self.queue
                .write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(gpu_atoms));
        }
        self.surface_atom_count = u32::try_from(surface_count).unwrap_or(0);
        self.atom_count = u32::try_from(gpu_atoms.len()).unwrap_or(0);
        self.fluid_tail_offset = self.atom_count;
        self.fluid_tail_cap = self.atom_capacity.saturating_sub(gpu_atoms.len());
        self.fluid_site_count = 0;
        self.cached_fluid_atoms.clear();
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;

        // Upload covalent bonds for Ball & Stick and Covalent Lattice (skipped in Space-Filling where vdW spheres enclose bonds).
        let mut gpu_bonds: Vec<GpuBond> = Vec::new();
        let draw_bonds = settings.show_bonds
            && settings.render_style != RenderStyle::SpaceFilling
            && n <= 150_000;
        if draw_bonds {
            let bond_r = if settings.render_style == RenderStyle::CovalentLattice {
                0.16
            } else {
                0.14
            };
            if let Some(dyn_bonds) = diag.dynamic_bonds {
                let formed = diag.formed_bonds.unwrap_or(&[]);
                for db in dyn_bonds {
                    let i = db.a;
                    let j = db.b;
                    let r_i = self.cached_radii.get(i).copied().unwrap_or(0.0);
                    let r_j = self.cached_radii.get(j).copied().unwrap_or(0.0);
                    if r_i <= 0.0 || r_j <= 0.0 {
                        continue;
                    }
                    let (Some(&pa), Some(&pb), Some(atom_i)) = (
                        self.cached_positions.get(i),
                        self.cached_positions.get(j),
                        assembly.atoms.get(i),
                    ) else {
                        continue;
                    };
                    let part_is_housing = if any_frozen_part {
                        frozen_parts
                            .get(usize::from(atom_i.part_id))
                            .copied()
                            .unwrap_or(false)
                    } else {
                        atom_i.part_id == 0
                    };
                    let cut_exempt = if part_is_housing { 0.0 } else { 1.0 };
                    let ao_i = ao_values.get(i).copied().unwrap_or(1.0);
                    let ao_j = ao_values.get(j).copied().unwrap_or(1.0);
                    let is_formed = formed.binary_search(&(i, j)).is_ok();
                    let is_stretched = db.stretch_ratio() > 1.12;
                    let (rgb, radius_scale, dim) = if is_formed {
                        ([0.16, 0.88, 0.48], 1.25_f32, 1.0_f32)
                    } else if is_stretched {
                        ([0.96, 0.68, 0.16], 1.15_f32, 0.96_f32)
                    } else {
                        let d = if settings.lens == ViewportLens::AtomicDrc {
                            0.45
                        } else {
                            0.85 * (0.5 * (ao_i + ao_j))
                        };
                        ([0.58, 0.59, 0.62], 1.0_f32, d)
                    };
                    let part_b = assembly
                        .atoms
                        .get(j)
                        .map_or(u32::from(atom_i.part_id), |aj| u32::from(aj.part_id));
                    let bond_rec = GpuBond {
                        a_pos: [pa.x, pa.y, pa.z, bond_r * radius_scale],
                        b_pos: [pb.x, pb.y, pb.z, dim],
                        color: [rgb[0], rgb[1], rgb[2], cut_exempt],
                        part_ids: [u32::from(atom_i.part_id), part_b, 0, 0],
                    };
                    self.cached_bond_slots.push((i, j, bond_rec));
                    gpu_bonds.push(bond_rec);
                }
            } else {
                for (i, atom) in assembly.atoms.iter().enumerate() {
                    let r_i = self.cached_radii.get(i).copied().unwrap_or(0.0);
                    if r_i <= 0.0 {
                        continue;
                    }
                    let Some(&pa) = self.cached_positions.get(i) else {
                        continue;
                    };
                    let part_is_housing = if any_frozen_part {
                        frozen_parts
                            .get(usize::from(atom.part_id))
                            .copied()
                            .unwrap_or(false)
                    } else {
                        atom.part_id == 0
                    };
                    let cut_exempt = if part_is_housing { 0.0 } else { 1.0 };
                    let ao_i = ao_values.get(i).copied().unwrap_or(1.0);
                    for bond in &atom.bonds {
                        let j = bond.target();
                        if j <= i {
                            continue;
                        }
                        let r_j = self.cached_radii.get(j).copied().unwrap_or(0.0);
                        if r_j <= 0.0 {
                            continue;
                        }
                        let Some(&pb) = self.cached_positions.get(j) else {
                            continue;
                        };
                        let ao_j = ao_values.get(j).copied().unwrap_or(1.0);
                        let dim = if settings.lens == ViewportLens::AtomicDrc {
                            0.45
                        } else {
                            0.85 * (0.5 * (ao_i + ao_j))
                        };
                        let part_b = assembly
                            .atoms
                            .get(j)
                            .map_or(u32::from(atom.part_id), |aj| u32::from(aj.part_id));
                        let bond_rec = GpuBond {
                            a_pos: [pa.x, pa.y, pa.z, bond_r],
                            b_pos: [pb.x, pb.y, pb.z, dim],
                            color: [0.58, 0.59, 0.62, cut_exempt],
                            part_ids: [u32::from(atom.part_id), part_b, 0, 0],
                        };
                        self.cached_bond_slots.push((i, j, bond_rec));
                        gpu_bonds.push(bond_rec);
                    }
                }
            }
        }

        // Always render reactive event bond markers (newly formed emerald / broken crimson-amber)
        // when the Reactive Event Markers overlay is enabled, even in Space-Filling mode.
        if settings.overlay_reactive_events {
            if let Some(formed) = diag.formed_bonds {
                for &(a, b) in formed {
                    if let (Some(&pa), Some(&pb)) =
                        (self.cached_positions.get(a), self.cached_positions.get(b))
                    {
                        let pa_part = self
                            .cached_part_ids
                            .get(a)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        let pb_part = self
                            .cached_part_ids
                            .get(b)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        gpu_bonds.push(GpuBond {
                            a_pos: [pa.x, pa.y, pa.z, 0.23],
                            b_pos: [pb.x, pb.y, pb.z, 1.0],
                            color: [0.16, 0.94, 0.58, 1.0],
                            part_ids: [pa_part, pb_part, 0, 0],
                        });
                    }
                }
            }
            if let Some(broken) = diag.broken_bonds {
                for &(a, b) in broken {
                    if let (Some(&pa), Some(&pb)) =
                        (self.cached_positions.get(a), self.cached_positions.get(b))
                    {
                        let pa_part = self
                            .cached_part_ids
                            .get(a)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        let pb_part = self
                            .cached_part_ids
                            .get(b)
                            .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                        // Render two short separated cleavage ticks near the endpoints to show bond cleavage.
                        let d = pb - pa;
                        let p_mid_a = pa + d * 0.34;
                        let p_mid_b = pb - d * 0.34;
                        for (s, e) in [(pa, p_mid_a), (p_mid_b, pb)] {
                            gpu_bonds.push(GpuBond {
                                a_pos: [s.x, s.y, s.z, 0.17],
                                b_pos: [e.x, e.y, e.z, 0.95],
                                color: [0.96, 0.34, 0.22, 1.0],
                                part_ids: [pa_part, pb_part, 0, 0],
                            });
                        }
                    }
                }
            }
        }

        // Collect exact analytical 3D torus-arc gizmo overlays (zero polygonization at any zoom).
        let mut gizmo_arcs: Vec<GpuGizmoArc> = Vec::new();

        // Render 3D directional torque/thrust drive indicators on actively driven joints in `Simulate`.
        if settings.overlay_joint_drives && !diag.joint_drives.is_empty() {
            append_joint_drive_overlays(&mut gpu_bonds, &mut gizmo_arcs, diag.joint_drives);
        }

        // Render 3D 5-axis tooltip approach cone & 300 K thermal jitter sphere in `Place` mode.
        if let Some(cone) = diag.approach_cone {
            append_approach_cone_overlays(&mut gpu_bonds, &mut gizmo_arcs, cone);
        }

        // Render interactive 3D Part Transform Gizmo (Translate arrows or Rotate rings) on selected part.
        if let Some(gizmo) = diag.transform_gizmo
            && matches!(
                gizmo.mode,
                TransformGizmoMode::Translate | TransformGizmoMode::Rotate
            )
        {
            append_transform_gizmo_overlays(&mut gpu_bonds, &mut gizmo_arcs, gizmo);
        }

        // Render live 3D closest-pair inter-part clearance beam, halo rings, and caliper arch
        // while Move/Rotate gizmo is active.
        if let Some(pair) = diag.closest_pair {
            let col = if pair.distance_a < 2.6 {
                [0.98, 0.24, 0.24, 1.0]
            } else if pair.distance_a < 3.2 {
                [0.98, 0.72, 0.18, 1.0]
            } else if pair.distance_a <= 3.85 {
                [0.20, 0.94, 0.58, 1.0]
            } else {
                [0.32, 0.82, 0.98, 1.0]
            };
            // Primary clearance strut between exact closest atom centers.
            push_overlay_capsule(&mut gpu_bonds, pair.pos_a, pair.pos_b, 0.34, col, 1.0);
            let dir = (pair.pos_b - pair.pos_a).normalize_or(Vec3::X);
            let ref_up = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
            let u_vec = dir.cross(ref_up).normalize_or(Vec3::Y);
            let v_vec = dir.cross(u_vec).normalize_or(Vec3::Z);
            // Caliper arch lifted perpendicular (+Z preferred) to the beam so it rises cleanly
            // above large vdW space-filling spheres and meshing gear teeth.
            let up_vec = if v_vec.z < 0.0 { -v_vec } else { v_vec };
            let lift = up_vec * 5.2;
            let top_a = pair.pos_a + lift;
            let top_b = pair.pos_b + lift;
            for (p0, p1, rad) in [
                (pair.pos_a, top_a, 0.22_f32),
                (pair.pos_b, top_b, 0.22_f32),
                (top_a, top_b, 0.30_f32),
            ] {
                push_overlay_capsule(&mut gpu_bonds, p0, p1, rad, col, 0.98);
            }
            // Smooth analytical end-cap halo rings clearing carbon/hydrogen vdW radii (1.70 Å).
            let ring_r = 2.05_f32;
            for center in [pair.pos_a, pair.pos_b] {
                push_gizmo_ring(&mut gizmo_arcs, center, dir, u_vec, ring_r, 0.18, col, 0.98);
            }
        }

        // Render live 3D Surface Chemistry & Doping zone boundary wireframe preview.
        if let Some(zone) = diag.chemistry_zone {
            let wire_r = (zone.radius_a * 0.014).clamp(0.09, 0.24);
            let col = if zone.is_planar {
                [0.30, 0.86, 0.98, 1.0]
            } else if zone.is_outer {
                [0.98, 0.74, 0.24, 1.0]
            } else {
                [0.24, 0.94, 0.64, 1.0]
            };
            let r = zone.radius_a.max(1.5);
            if zone.is_planar {
                let z = zone.origin.z + zone.plane_z_a;
                let center = Vec3::new(zone.origin.x, zone.origin.y, z);
                push_gizmo_ring(
                    &mut gizmo_arcs,
                    center,
                    Vec3::Z,
                    Vec3::X,
                    r,
                    wire_r,
                    col,
                    0.92,
                );
                for (dx, dy) in [(r, 0.0), (0.0, r)] {
                    let p0 = Vec3::new(zone.origin.x - dx, zone.origin.y - dy, z);
                    let p1 = Vec3::new(zone.origin.x + dx, zone.origin.y + dy, z);
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, wire_r * 0.75, col, 0.72);
                }
            } else {
                let hh = zone.half_height_a.max(4.0);
                for z_val in [zone.origin.z - hh, zone.origin.z, zone.origin.z + hh] {
                    push_gizmo_ring(
                        &mut gizmo_arcs,
                        Vec3::new(zone.origin.x, zone.origin.y, z_val),
                        Vec3::Z,
                        Vec3::X,
                        r,
                        wire_r,
                        col,
                        0.92,
                    );
                }
                for rib in 0..8usize {
                    let ang = std::f32::consts::TAU * (rib as f32) / 8.0;
                    let x = zone.origin.x + r * ang.cos();
                    let y = zone.origin.y + r * ang.sin();
                    let p0 = Vec3::new(x, y, zone.origin.z - hh);
                    let p1 = Vec3::new(x, y, zone.origin.z + hh);
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, wire_r * 0.72, col, 0.70);
                }
            }
        }

        // Render a subtle analytical working-plane origin reticle on a 0-atom empty canvas so
        // beginners have immediate 3D spatial grounding before dropping their first atom.
        if assembly.atoms.is_empty() && diag.shape_fill.is_none() {
            let reticle_col = [0.22, 0.78, 0.86, 1.0];
            push_gizmo_ring(
                &mut gizmo_arcs,
                Vec3::ZERO,
                Vec3::Z,
                Vec3::X,
                1.6,
                0.045,
                reticle_col,
                0.55,
            );
            push_overlay_capsule(
                &mut gpu_bonds,
                Vec3::new(-2.4, 0.0, 0.0),
                Vec3::new(2.4, 0.0, 0.0),
                0.04,
                reticle_col,
                0.42,
            );
            push_overlay_capsule(
                &mut gpu_bonds,
                Vec3::new(0.0, -2.4, 0.0),
                Vec3::new(0.0, 2.4, 0.0),
                0.04,
                reticle_col,
                0.42,
            );
        }

        // Render live 3D Freehand Draw analytical ghost bond capsules & snap-target halo rings.
        if let Some(ghost) = diag.freehand_ghost {
            append_freehand_ghost_overlays(
                &mut gpu_bonds,
                &mut gizmo_arcs,
                ghost,
                settings.render_style,
            );
        }

        // Render live 3D analytical Box / Cylinder / Sphere crystal-fill wireframe & handle collars.
        if let Some(sf) = diag.shape_fill {
            append_shape_fill_overlays(&mut gpu_bonds, &mut gizmo_arcs, sf);
        }

        // Always render bright warm-gold 3D caliper measurement struts between selected caliper atoms.
        let caliper_chain: Vec<usize> = settings.caliper_atoms.iter().flatten().copied().collect();
        for pair in caliper_chain.windows(2) {
            if let [a, b] = *pair
                && let (Some(&pa), Some(&pb)) =
                    (self.cached_positions.get(a), self.cached_positions.get(b))
            {
                let pa_part = self
                    .cached_part_ids
                    .get(a)
                    .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                let pb_part = self
                    .cached_part_ids
                    .get(b)
                    .map_or(WORLD_OVERLAY_PART, |&p| u32::from(p));
                gpu_bonds.push(GpuBond {
                    a_pos: [pa.x, pa.y, pa.z, 0.19],
                    b_pos: [pb.x, pb.y, pb.z, 1.0],
                    color: [0.98, 0.78, 0.22, 1.0],
                    part_ids: [pa_part, pb_part, 0, BOND_SHAPE_CAPSULE],
                });
            }
        }

        // Render crisp 3D kinematic mate axis & cutaway plane gizmo overlays (`cut_exempt = 1.0`).
        if (settings.show_mate_gizmo || settings.show_cutaway_frame)
            && let Some(bb) = self.scene_bounds
        {
            let bb_min = Vec3::new(bb.min.x as f32, bb.min.y as f32, bb.min.z as f32);
            let bb_max = Vec3::new(bb.max.x as f32, bb.max.y as f32, bb.max.z as f32);
            let diag = (bb_max - bb_min).length().max(4.0);
            let gizmo_r = (diag * 0.0038).clamp(0.08, 0.35);

            // 1. Active kinematic mate axis gizmo (Optical Teal axis rod + directional ticks/ring).
            if settings.show_mate_gizmo
                && let Some(mate) = assembly
                    .mates
                    .get(settings.active_mate_idx)
                    .or_else(|| assembly.mates.first())
            {
                let (origin, dir, is_rotary) = match *mate {
                    eutactic_core::KinematicMate::Revolute {
                        axis_origin,
                        axis_dir,
                        ..
                    }
                    | eutactic_core::KinematicMate::Helical {
                        axis_origin,
                        axis_dir,
                        ..
                    } => (
                        Vec3::new(
                            axis_origin.x as f32,
                            axis_origin.y as f32,
                            axis_origin.z as f32,
                        ),
                        Vec3::new(axis_dir.x as f32, axis_dir.y as f32, axis_dir.z as f32)
                            .normalize_or(Vec3::Z),
                        true,
                    ),
                    eutactic_core::KinematicMate::Prismatic {
                        part_id, axis_dir, ..
                    } => {
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0usize;
                        for (a, &p) in assembly.atoms.iter().zip(self.cached_positions.iter()) {
                            if a.part_id == part_id {
                                sum += p;
                                cnt += 1;
                            }
                        }
                        let c = if cnt > 0 {
                            let rest_c = sum / (cnt as f32);
                            let tf = mate_rigid_tfs
                                .get(usize::from(part_id))
                                .copied()
                                .unwrap_or(eutactic_core::RigidTransform::IDENTITY);
                            let posed = tf.transform_point(DVec3::new(
                                f64::from(rest_c.x),
                                f64::from(rest_c.y),
                                f64::from(rest_c.z),
                            ));
                            Vec3::new(posed.x as f32, posed.y as f32, posed.z as f32)
                        } else {
                            0.5 * (bb_min + bb_max)
                        };
                        (
                            c,
                            Vec3::new(axis_dir.x as f32, axis_dir.y as f32, axis_dir.z as f32)
                                .normalize_or(Vec3::Z),
                            false,
                        )
                    }
                    eutactic_core::KinematicMate::Fixed { .. } => (Vec3::ZERO, Vec3::ZERO, false),
                };

                if dir.length_squared() > 0.5 {
                    let axis_extent = 0.5 * (bb_max - bb_min).abs().dot(dir.abs());
                    let half_span = (axis_extent + 5.0).max(4.0);
                    let p0 = origin - dir * half_span;
                    let p1 = origin + dir * half_span;
                    let teal = [0.16, 0.86, 0.88, 1.0];
                    push_overlay_capsule(&mut gpu_bonds, p0, p1, gizmo_r, teal, 0.95);

                    let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                    let u = dir.cross(ref_v).normalize_or(Vec3::Y);

                    if is_rotary {
                        // Exact analytical 360° rotation collar around the +dir end of the axis.
                        let ring_r = (diag * 0.08).clamp(1.2, 5.5);
                        let ring_c = p1 - dir * (half_span * 0.12);
                        push_gizmo_ring(
                            &mut gizmo_arcs,
                            ring_c,
                            dir,
                            u,
                            ring_r,
                            gizmo_r * 0.82,
                            teal,
                            0.94,
                        );
                    } else {
                        // Draw crisp solid machined cone arrowheads at both ends for prismatic slide axes.
                        let head_len = (diag * 0.09).clamp(1.4, 5.2);
                        let head_r = (gizmo_r * 2.75).max(head_len * 0.28);
                        push_cone_arrowhead(
                            &mut gpu_bonds,
                            p1 - dir * head_len,
                            p1,
                            head_r,
                            teal,
                            0.98,
                        );
                        push_cone_arrowhead(
                            &mut gpu_bonds,
                            p0 + dir * head_len,
                            p0,
                            head_r,
                            teal,
                            0.98,
                        );
                    }
                }
            }

            // 2. Cutaway plane boundary frame wire overlay when any slice plane is active.
            if settings.show_cutaway_frame {
                let cmin = bb_min - Vec3::splat(2.0);
                let cmax_full = bb_max + Vec3::splat(2.0);
                let span = cmax_full - cmin;
                let frame_r = (gizmo_r * 0.65).clamp(0.06, 0.22);
                let frame_col = [0.46, 0.74, 0.98, 1.0];
                let push_quad = |bonds: &mut Vec<GpuBond>, pts: [Vec3; 4]| {
                    for k in 0..4 {
                        let a = pts[k];
                        let b = pts[(k + 1) % 4];
                        push_overlay_capsule(bonds, a, b, frame_r, frame_col, 0.82);
                    }
                };
                if settings.slice_x < 0.999 {
                    let x = cmin.x + span.x * settings.slice_x.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(x, cmin.y, cmin.z),
                            Vec3::new(x, cmax_full.y, cmin.z),
                            Vec3::new(x, cmax_full.y, cmax_full.z),
                            Vec3::new(x, cmin.y, cmax_full.z),
                        ],
                    );
                }
                if settings.slice_y < 0.999 {
                    let y = cmin.y + span.y * settings.slice_y.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(cmin.x, y, cmin.z),
                            Vec3::new(cmax_full.x, y, cmin.z),
                            Vec3::new(cmax_full.x, y, cmax_full.z),
                            Vec3::new(cmin.x, y, cmax_full.z),
                        ],
                    );
                }
                if settings.slice_z < 0.999 {
                    let z = cmin.z + span.z * settings.slice_z.clamp(0.05, 1.0);
                    push_quad(
                        &mut gpu_bonds,
                        [
                            Vec3::new(cmin.x, cmin.y, z),
                            Vec3::new(cmax_full.x, cmin.y, z),
                            Vec3::new(cmax_full.x, cmax_full.y, z),
                            Vec3::new(cmin.x, cmax_full.y, z),
                        ],
                    );
                }
            }
        }

        if gpu_bonds.len() > self.bond_capacity {
            self.bond_capacity = gpu_bonds.len().next_power_of_two().max(32_768);
            self.bond_buf = create_storage_buf(
                &self.device,
                "eutactic-bonds",
                self.bond_capacity,
                std::mem::size_of::<GpuBond>(),
            );
            rebind = true;
        }
        if !gpu_bonds.is_empty() {
            self.queue
                .write_buffer(&self.bond_buf, 0, bytemuck::cast_slice(&gpu_bonds));
        }
        self.bond_count = u32::try_from(gpu_bonds.len()).unwrap_or(0);

        if gizmo_arcs.len() > self.gizmo_arc_capacity {
            self.gizmo_arc_capacity = gizmo_arcs.len().next_power_of_two().max(256);
            self.gizmo_arc_buf = create_storage_buf(
                &self.device,
                "eutactic-gizmo-arcs",
                self.gizmo_arc_capacity,
                std::mem::size_of::<GpuGizmoArc>(),
            );
            rebind = true;
        }
        if !gizmo_arcs.is_empty() {
            self.queue
                .write_buffer(&self.gizmo_arc_buf, 0, bytemuck::cast_slice(&gizmo_arcs));
        }
        self.gizmo_arc_count = u32::try_from(gizmo_arcs.len()).unwrap_or(0);

        let needed_parts = visible_parts.len().max(mate_rigid_tfs.len()).max(1);
        if needed_parts > self.part_transform_capacity {
            self.part_transform_capacity = needed_parts.next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            rebind = true;
        }
        // Seed per-part GPU transforms from active kinematic mates (multibody playback and
        // live mate/gizmo drags push updated `Mat4` matrices via `update_part_transforms`
        // without rewriting `atom_buf`).
        self.cached_part_transforms
            .resize(self.part_transform_capacity, IDENTITY_MAT4);
        self.cached_part_transforms.fill(IDENTITY_MAT4);
        for (dst, &tf) in self
            .cached_part_transforms
            .iter_mut()
            .zip(mate_rigid_tfs.iter())
        {
            *dst = eutactic_phys::rigid_to_mat4_f32(tf);
        }
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(&self.cached_part_transforms),
        );

        if rebind {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }
    }

    /// Zero-rebuild GPU base upload for M12 Additive Nanofactory playback.
    ///
    /// Packs `atom_buf` into three contiguous regions:
    /// - `[0..static_surf_len]`: static workstation + downward tooltip surface atoms (baked cavity AO once)
    /// - `[static_surf_len..static_surf_len + wp_slot_cap]`: pre-allocated live growing workpiece tail
    /// - `[static_surf_len + wp_slot_cap..]`: static workstation bulk-interior atoms (revealed on cutaway)
    ///
    /// Subsequent growth steps call [`patch_factory_workpiece`](Self::patch_factory_workpiece) to write
    /// only the tiny workpiece tail (`< 0.1 ms`), keeping live playback locked at `60–120 fps`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_factory_base(
        &mut self,
        workstation: &Assembly,
        workpiece: &Assembly,
        workpiece_part_id: u16,
        workpiece_z_offset: f64,
        highlight_sids: &[u32],
        settings: ViewportSettings,
        refit_camera: bool,
    ) {
        let positions = workstation.posed_positions();
        let ws_n = workstation.atoms.len();
        let mut bounds = workstation.posed_bounds();
        for a in &workpiece.atoms {
            let p = DVec3::new(a.pos[0], a.pos[1], a.pos[2] + workpiece_z_offset);
            bounds = Some(match bounds {
                Some(mut bb) => {
                    bb.min = bb.min.min(p);
                    bb.max = bb.max.max(p);
                    bb
                }
                None => Aabb { min: p, max: p },
            });
        }
        self.scene_bounds = bounds;
        if let Some(bb) = self.scene_bounds {
            self.camera.set_scene_bounds(bb);
            if refit_camera {
                self.camera.fit_bounds(bb);
                // Frame cleanly through the wide open front bay between hexapod struts 0 & 1 (`yaw = 0.0`)
                // so the downward tooltip probe and growing crystal are unobstructed from the first frame.
                self.camera.yaw = 0.0;
                self.camera.pitch = 0.28;
            }
        }

        let mut visible_parts = vec![true; workstation.parts.len().max(1)];
        let mut frozen_parts = vec![false; workstation.parts.len().max(1)];
        let mut any_frozen_part = false;
        for part in &workstation.parts {
            if let Some(slot) = visible_parts.get_mut(usize::from(part.id)) {
                *slot = part.visible;
            }
            if let Some(slot) = frozen_parts.get_mut(usize::from(part.id)) {
                *slot = part.frozen;
                any_frozen_part |= part.frozen;
            }
        }

        let needs_classic_ao = settings.cavity_ao.effective(self.cavity_ao.has_weights())
            == crate::cavity_ao::CavityAoMode::ClassicCpu;
        let ao_key = (
            u64::MAX,
            ws_n,
            settings.hide_hydrogens,
            needs_classic_ao,
            visible_parts.clone(),
        );
        let can_reuse_ao = self.cached_ao.len() == ws_n
            && self.cached_bulk_interior.len() == ws_n
            && self.cached_ao_key.as_ref() == Some(&ao_key);
        if !can_reuse_ao {
            let (ao_vals, interior_flags) = if needs_classic_ao {
                compute_baked_cavity_ao_and_interior(
                    workstation,
                    &positions,
                    &visible_parts,
                    settings.hide_hydrogens,
                )
            } else {
                let interior = if settings.render_style == RenderStyle::SpaceFilling {
                    compute_bulk_interior_only(
                        workstation,
                        &positions,
                        &visible_parts,
                        settings.hide_hydrogens,
                    )
                } else {
                    vec![false; ws_n]
                };
                (vec![1.0_f32; ws_n], interior)
            };
            self.cached_ao = ao_vals;
            self.cached_bulk_interior = interior_flags;
            self.cached_ao_key = Some(ao_key);
        }
        let ao_values = &self.cached_ao;
        let bulk_interior = &self.cached_bulk_interior;

        let mut surface_atoms = Vec::with_capacity(ws_n);
        let mut interior_atoms = Vec::new();
        let total_pick_cap = ws_n + workpiece.atoms.len() + 2048;
        self.cached_positions.clear();
        self.cached_positions.reserve(total_pick_cap);
        self.cached_radii.clear();
        self.cached_radii.reserve(total_pick_cap);
        self.cached_cut_exempt.clear();
        self.cached_cut_exempt.reserve(total_pick_cap);
        self.cached_part_ids.clear();
        self.cached_part_ids.reserve(total_pick_cap);
        self.cached_gpu_atoms.clear();
        self.atom_to_gpu_slot.clear();
        self.cached_bond_slots.clear();

        for (idx, (atom, pos)) in workstation.atoms.iter().zip(positions.iter()).enumerate() {
            let p3 = Vec3::new(pos.x as f32, pos.y as f32, pos.z as f32);
            let is_vis = visible_parts
                .get(usize::from(atom.part_id))
                .copied()
                .unwrap_or(true)
                && !(settings.hide_hydrogens && atom.element == Element::H);
            let radius = if is_vis {
                match settings.render_style {
                    RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                    RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                    RenderStyle::CovalentLattice => 0.21,
                }
            } else {
                0.0
            };

            self.cached_positions.push(p3);
            self.cached_radii.push(radius);
            self.cached_part_ids.push(atom.part_id);

            let rgb = match settings.lens {
                ViewportLens::Subassembly => part_palette(atom.part_id),
                _ => atom.element.cpk_rgb(),
            };
            let is_tip_active = atom.flags.contains(AtomFlags::ACTIVE_SITE);
            let state = u32::from(is_tip_active);
            let part_is_housing = if any_frozen_part {
                frozen_parts
                    .get(usize::from(atom.part_id))
                    .copied()
                    .unwrap_or(false)
            } else {
                atom.part_id == 0
            };
            let cut_exempt = u32::from(!part_is_housing);
            self.cached_cut_exempt.push(!part_is_housing);
            let ao = ao_values.get(idx).copied().unwrap_or(1.0);
            let is_interior = bulk_interior.get(idx).copied().unwrap_or(false) && state == 0;

            let gpu_atom = GpuAtom {
                pos_radius: [p3.x, p3.y, p3.z, radius],
                color_ao: [rgb[0], rgb[1], rgb[2], ao],
                flags: [
                    state,
                    cut_exempt,
                    u32::from(is_interior),
                    u32::from(atom.part_id),
                ],
            };
            if is_interior {
                interior_atoms.push(gpu_atom);
            } else {
                surface_atoms.push(gpu_atom);
            }
        }

        let static_surface_len = surface_atoms.len();
        let wp_slot_cap = (workpiece.atoms.len() + 2048).max(4096);
        let wp_gpu = build_factory_workpiece_gpu_atoms(
            workpiece,
            workpiece_part_id,
            workpiece_z_offset,
            highlight_sids,
            settings,
            &mut self.cached_positions,
            &mut self.cached_radii,
            &mut self.cached_part_ids,
            &mut self.cached_cut_exempt,
        );

        let total_atoms = static_surface_len + wp_slot_cap + interior_atoms.len();
        let mut gpu_atoms = Vec::with_capacity(total_atoms);
        gpu_atoms.extend_from_slice(&surface_atoms);
        gpu_atoms.extend_from_slice(&wp_gpu);
        gpu_atoms.resize(static_surface_len + wp_slot_cap, GpuAtom::zeroed());
        gpu_atoms.extend_from_slice(&interior_atoms);

        let mut rebind = false;
        if gpu_atoms.len() > self.atom_capacity {
            self.atom_capacity = gpu_atoms.len().next_power_of_two().max(16_384);
            self.atom_buf = create_storage_buf(
                &self.device,
                "eutactic-atoms",
                self.atom_capacity,
                std::mem::size_of::<GpuAtom>(),
            );
            rebind = true;
        }
        if !gpu_atoms.is_empty() {
            self.queue
                .write_buffer(&self.atom_buf, 0, bytemuck::cast_slice(&gpu_atoms));
        }

        self.factory_static_surface_len = Some(static_surface_len);
        self.factory_wp_slot_cap = wp_slot_cap;
        self.factory_prev_wp_len = workpiece.atoms.len();
        self.factory_base_atom_count = ws_n;
        self.surface_atom_count =
            u32::try_from(static_surface_len + workpiece.atoms.len()).unwrap_or(0);
        self.atom_count = u32::try_from(gpu_atoms.len()).unwrap_or(0);
        self.cached_gpu_atoms = gpu_atoms;
        self.fluid_site_count = 0;
        self.cached_fluid_atoms.clear();
        self.bond_count = 0;
        self.gizmo_arc_count = 0;

        let needed_parts = usize::from(workpiece_part_id) + 1;
        if needed_parts > self.part_transform_capacity {
            self.part_transform_capacity = needed_parts.next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            rebind = true;
        }
        self.cached_part_transforms
            .resize(self.part_transform_capacity, IDENTITY_MAT4);
        self.cached_part_transforms.fill(IDENTITY_MAT4);
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(&self.cached_part_transforms),
        );

        if rebind {
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }

        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches ONLY the growing workpiece tail inside `atom_buf` (`< 0.1 ms`, zero workstation rebuild
    /// and zero cavity-AO recomputation). Returns `false` if a full base upload is required.
    pub fn patch_factory_workpiece(
        &mut self,
        workpiece: &Assembly,
        workpiece_part_id: u16,
        workpiece_z_offset: f64,
        highlight_sids: &[u32],
        settings: ViewportSettings,
    ) -> bool {
        let Some(static_surf) = self.factory_static_surface_len else {
            return false;
        };
        if workpiece.atoms.len() > self.factory_wp_slot_cap {
            return false;
        }
        self.cached_positions.truncate(self.factory_base_atom_count);
        self.cached_radii.truncate(self.factory_base_atom_count);
        self.cached_part_ids.truncate(self.factory_base_atom_count);
        self.cached_cut_exempt
            .truncate(self.factory_base_atom_count);

        let mut wp_gpu = build_factory_workpiece_gpu_atoms(
            workpiece,
            workpiece_part_id,
            workpiece_z_offset,
            highlight_sids,
            settings,
            &mut self.cached_positions,
            &mut self.cached_radii,
            &mut self.cached_part_ids,
            &mut self.cached_cut_exempt,
        );
        let new_len = wp_gpu.len();
        if new_len < self.factory_prev_wp_len {
            wp_gpu.resize(self.factory_prev_wp_len, GpuAtom::zeroed());
        }
        if !wp_gpu.is_empty() {
            let byte_offset = (static_surf * std::mem::size_of::<GpuAtom>()) as u64;
            self.queue
                .write_buffer(&self.atom_buf, byte_offset, bytemuck::cast_slice(&wp_gpu));
            let end_slot = static_surf + wp_gpu.len();
            if end_slot <= self.cached_gpu_atoms.len() {
                self.cached_gpu_atoms[static_surf..end_slot].copy_from_slice(&wp_gpu);
            }
        }

        self.factory_prev_wp_len = new_len;
        self.surface_atom_count = u32::try_from(static_surf + new_len).unwrap_or(0);
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
        true
    }

    /// Zero-CPU-vertex-rewrite GPU transform update for M11 live multibody co-simulation.
    ///
    /// Uploads only `transforms.len() × 64` bytes directly to `impostors.wgsl`'s
    /// `part_transforms` storage buffer (`< 5 µs` even on `10⁵–10⁶`-atom machines).
    pub fn update_part_transforms(&mut self, transforms: &[[[f32; 4]; 4]]) {
        if transforms.is_empty() {
            return;
        }
        if transforms.len() > self.part_transform_capacity {
            self.part_transform_capacity = transforms.len().next_power_of_two().max(64);
            self.part_transform_buf = create_storage_buf(
                &self.device,
                "eutactic-part-transforms",
                self.part_transform_capacity,
                std::mem::size_of::<[[f32; 4]; 4]>(),
            );
            self.cached_part_transforms
                .resize(self.part_transform_capacity, IDENTITY_MAT4);
            self.bind_group = create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.atom_buf,
                &self.bond_buf,
                &self.part_transform_buf,
                &self.gizmo_arc_buf,
            );
            if self.cavity_ao.rebind_scene_buffers(
                &self.device,
                &self.queue,
                self.atom_capacity,
                &self.atom_buf,
                &self.part_transform_buf,
            ) {
                self.shadow_bind_group = create_shadow_bind_group(
                    &self.device,
                    &self.shadow_bind_group_layout,
                    &self.shadow_view,
                    &self.shadow_sampler,
                    &self.cavity_ao,
                );
            }
        }
        for (dst, &src) in self
            .cached_part_transforms
            .iter_mut()
            .zip(transforms.iter())
        {
            *dst = src;
        }
        self.queue.write_buffer(
            &self.part_transform_buf,
            0,
            bytemuck::cast_slice(transforms),
        );
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches live explicit 6-DOF working-fluid interaction spheres into the reserved tail of
    /// `atom_buf` (`< 10 µs`, zero solid-scene rebuild and zero AO recomputation).
    pub fn patch_fluid_sites(
        &mut self,
        sites: &[eutactic_phys::FluidSiteRender],
        settings: ViewportSettings,
    ) {
        if sites.is_empty() || self.fluid_tail_cap == 0 {
            if self.fluid_site_count != 0 {
                self.fluid_site_count = 0;
                self.cached_fluid_atoms.clear();
                self.upload_rev = self.upload_rev.wrapping_add(1);
                self.last_render_key = None;
            }
            return;
        }
        let count = sites.len().min(self.fluid_tail_cap);
        let radius_scale = match settings.render_style {
            RenderStyle::SpaceFilling => 1.0_f32,
            RenderStyle::BallAndStick => 0.72_f32,
            RenderStyle::CovalentLattice => 0.55_f32,
        };
        let mut gpu_fluid = Vec::with_capacity(count);
        for s in sites.iter().take(count) {
            gpu_fluid.push(GpuAtom {
                pos_radius: [
                    s.pos_a[0],
                    s.pos_a[1],
                    s.pos_a[2],
                    (s.radius_a * radius_scale).max(0.25),
                ],
                color_ao: [s.color_rgb[0], s.color_rgb[1], s.color_rgb[2], 1.0],
                // Exempt from housing-only cutaway (`1`) so slicing the chamber reveals live gas!
                flags: [0, 1, 0, WORLD_OVERLAY_PART],
            });
        }
        let byte_offset = (self.fluid_tail_offset as usize * std::mem::size_of::<GpuAtom>()) as u64;
        self.queue.write_buffer(
            &self.atom_buf,
            byte_offset,
            bytemuck::cast_slice(&gpu_fluid),
        );
        self.fluid_site_count = u32::try_from(count).unwrap_or(0);
        self.cached_fluid_atoms = gpu_fluid;
        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Patches a small local set of atom positions and their incident covalent bonds directly inside
    /// `atom_buf` and `bond_buf` (`< 50 µs`, zero AO rebuild or buffer reallocation) for interactive
    /// live-FIRE atomic sculpting.
    pub fn patch_local_positions(
        &mut self,
        updates: &[(usize, [f32; 3])],
        anchor_atom: Option<usize>,
    ) {
        if updates.is_empty() || self.atom_to_gpu_slot.is_empty() {
            return;
        }
        let n = self.cached_positions.len();
        if self.sculpt_patch_mark.len() < n {
            self.sculpt_patch_mark.resize(n, 0);
        }
        self.sculpt_patch_epoch = self.sculpt_patch_epoch.wrapping_add(1);
        if self.sculpt_patch_epoch == 0 {
            self.sculpt_patch_mark.fill(0);
            self.sculpt_patch_epoch = 1;
        }
        let epoch = self.sculpt_patch_epoch;
        let atom_stride = std::mem::size_of::<GpuAtom>() as u64;

        for &(atom_idx, pos) in updates {
            if let Some(cp) = self.cached_positions.get_mut(atom_idx) {
                *cp = Vec3::from_array(pos);
            }
            if let Some(mark) = self.sculpt_patch_mark.get_mut(atom_idx) {
                *mark = epoch;
            }
            if let Some(&slot) = self.atom_to_gpu_slot.get(atom_idx)
                && let Some(gpu_atom) = self.cached_gpu_atoms.get_mut(slot)
            {
                gpu_atom.pos_radius[0] = pos[0];
                gpu_atom.pos_radius[1] = pos[1];
                gpu_atom.pos_radius[2] = pos[2];
                if anchor_atom == Some(atom_idx) {
                    gpu_atom.flags[0] = 1;
                }
                let byte_offset = (slot as u64) * atom_stride;
                self.queue
                    .write_buffer(&self.atom_buf, byte_offset, bytemuck::bytes_of(gpu_atom));
            }
        }

        if !self.cached_bond_slots.is_empty() {
            let bond_stride = std::mem::size_of::<GpuBond>() as u64;
            for (slot, (a, b, bond_rec)) in self.cached_bond_slots.iter_mut().enumerate() {
                let touched_a = self.sculpt_patch_mark.get(*a).copied() == Some(epoch);
                let touched_b = self.sculpt_patch_mark.get(*b).copied() == Some(epoch);
                if !touched_a && !touched_b {
                    continue;
                }
                if let Some(&pa) = self.cached_positions.get(*a) {
                    bond_rec.a_pos[0] = pa.x;
                    bond_rec.a_pos[1] = pa.y;
                    bond_rec.a_pos[2] = pa.z;
                }
                if let Some(&pb) = self.cached_positions.get(*b) {
                    bond_rec.b_pos[0] = pb.x;
                    bond_rec.b_pos[1] = pb.y;
                    bond_rec.b_pos[2] = pb.z;
                }
                let byte_offset = (slot as u64) * bond_stride;
                self.queue
                    .write_buffer(&self.bond_buf, byte_offset, bytemuck::bytes_of(bond_rec));
            }
        }

        self.upload_rev = self.upload_rev.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Projects a normalized viewport UV `(u, v)` onto the camera-facing plane through `world_point`
    /// (Ångströms), returning the 3D world intersection point.
    #[must_use]
    pub fn ray_plane_intersection_at_uv(&self, u: f32, v: f32, world_point: Vec3) -> Option<Vec3> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        self.camera
            .ray_plane_intersection_at_uv(u, v, aspect, world_point)
    }

    /// Converts a world-space point into the rest-coordinate frame of `part_id` using the active
    /// uploaded rigid transform for that part.
    #[must_use]
    pub fn world_to_part_rest(&self, part_id: u16, world_point: Vec3) -> Vec3 {
        if let Some(cols) = self.cached_part_transforms.get(usize::from(part_id)) {
            glam::Mat4::from_cols_array_2d(cols)
                .inverse()
                .transform_point3(world_point)
        } else {
            world_point
        }
    }

    /// Converts a rest-coordinate point on `part_id` into world space using the active uploaded
    /// rigid transform for that part.
    #[must_use]
    pub fn part_rest_to_world(&self, part_id: u16, rest_point: Vec3) -> Vec3 {
        if let Some(cols) = self.cached_part_transforms.get(usize::from(part_id)) {
            glam::Mat4::from_cols_array_2d(cols).transform_point3(rest_point)
        } else {
            rest_point
        }
    }

    /// Encodes one 3D impostor frame only when camera, viewport size, scene upload, or
    /// shading/cutaway settings changed since the previous frame (`0 ms` GPU when static).
    pub fn render_if_dirty(&mut self, settings: ViewportSettings) -> Option<wgpu::CommandBuffer> {
        self.render_if_dirty_with_activity(settings, false)
    }

    /// Target sample count for live interactive path-traced viewport convergence.
    #[must_use]
    pub const fn live_pathtrace_target_spp(settings: ViewportSettings) -> u32 {
        match settings.pathtrace_denoiser {
            crate::pathtracer_denoiser::DenoiserMode::Neural
                if cfg!(feature = "bundled-denoiser") =>
            {
                16
            }
            _ => 64,
        }
    }

    /// Returns `(spp_done, target_spp, denoiser_active)` when live path-traced viewport is enabled.
    #[must_use]
    pub fn live_pathtrace_status(&self, settings: ViewportSettings) -> Option<(u32, u32, bool)> {
        if !settings.live_pathtrace {
            return None;
        }
        let denoiser_active = settings.pathtrace_denoiser
            == crate::pathtracer_denoiser::DenoiserMode::Neural
            && (self
                .pathtracer
                .as_ref()
                .map_or(cfg!(feature = "bundled-denoiser"), |pt| pt.has_denoiser()));
        let target = if denoiser_active { 16 } else { 64 };
        Some((self.live_pt_spp_done.min(target), target, denoiser_active))
    }

    /// Returns `true` while live interactive path-tracing is debouncing or accumulating toward target spp.
    #[must_use]
    pub fn needs_live_pathtrace_step(&self, settings: ViewportSettings) -> bool {
        if !settings.live_pathtrace {
            return false;
        }
        let target = self
            .live_pathtrace_status(settings)
            .map_or(16, |(_, t, _)| t);
        self.live_pt_spp_done < target
    }

    /// Encodes either an analytical impostor frame (when camera/scene changed) or one progressive
    /// live WGSL path-tracing + neural-denoising step directly into `color_texture` after ~90 ms
    /// of stillness (`0%` idle GPU once converged).
    pub fn render_if_dirty_with_activity(
        &mut self,
        settings: ViewportSettings,
        animating: bool,
    ) -> Option<wgpu::CommandBuffer> {
        let key = RenderStateKey::from_state(
            self.width,
            self.height,
            self.upload_rev,
            &self.camera,
            settings,
        );
        if self.last_render_key != Some(key) {
            self.last_render_key = Some(key);
            self.live_pt_spp_done = 0;
            self.live_pt_idle_since = if settings.live_pathtrace && !animating {
                Some(web_time::Instant::now())
            } else {
                None
            };
            return Some(self.render(settings));
        }

        if !settings.live_pathtrace || animating {
            self.live_pt_spp_done = 0;
            self.live_pt_idle_since = None;
            return None;
        }

        let target_spp = self
            .live_pathtrace_status(settings)
            .map_or(16, |(_, t, _)| t);
        if self.live_pt_spp_done >= target_spp {
            return None;
        }

        let idle_since = self
            .live_pt_idle_since
            .get_or_insert_with(web_time::Instant::now);
        if self.live_pt_spp_done == 0 && idle_since.elapsed() < web_time::Duration::from_millis(90)
        {
            return None;
        }

        let scene_key = self.upload_rev.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(settings.render_style as u32) << 40)
            ^ (u64::from(settings.slice_x.to_bits()) << 8)
            ^ (u64::from(settings.slice_y.to_bits()).rotate_left(17))
            ^ (u64::from(settings.slice_z.to_bits()).rotate_left(33))
            ^ u64::from(settings.cut_housing_only);
        if self.live_pt_scene_key != scene_key || self.pathtracer.is_none() {
            let scene = self.build_pathtrace_scene(settings);
            let dev = Arc::clone(&self.device);
            let q = Arc::clone(&self.queue);
            let pt = self
                .pathtracer
                .get_or_insert_with(|| crate::pathtracer::StudioPathTracer::new(dev, q));
            pt.upload_live_scene(&scene, scene_key);
            self.live_pt_scene_key = scene_key;
        }

        let chunk_spp = if self.live_pt_spp_done == 0 {
            4.min(target_spp)
        } else {
            (target_spp - self.live_pt_spp_done).min(4)
        };
        let reset = self.live_pt_spp_done == 0;
        let offset = self.live_pt_spp_done;
        let cfg = Self::pathtrace_config_for(settings, self.width, self.height, target_spp);
        let cmd = self.pathtracer.as_mut().and_then(|pt| {
            pt.step_live_to_texture(
                self.camera,
                cfg,
                &self.color_texture,
                reset,
                offset,
                chunk_spp,
            )
        });
        if cmd.is_some() {
            self.live_pt_spp_done = self.live_pt_spp_done.saturating_add(chunk_spp);
        }
        cmd
    }

    /// Encodes one 3D impostor frame into a `wgpu::CommandBuffer` for `lumina-ui`'s pre-render hook.
    #[must_use]
    pub fn render(&self, settings: ViewportSettings) -> wgpu::CommandBuffer {
        self.render_to_views(
            settings,
            self.width,
            self.height,
            &self.color_view,
            &self.depth_view,
        )
    }

    fn render_to_views(
        &self,
        settings: ViewportSettings,
        width: u32,
        height: u32,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::CommandBuffer {
        let aspect = width as f32 / height.max(1) as f32;
        let view = self.camera.view_matrix();
        let proj = self.camera.proj_matrix(aspect);
        let vp = proj * view;
        let eye = self.camera.eye();
        let near_plane = self.camera.near_plane();
        let cutaway_active =
            settings.slice_x < 0.999 || settings.slice_y < 0.999 || settings.slice_z < 0.999;

        let (clip_min, clip_max) =
            compute_cutaway_clip_bounds(self.scene_bounds, settings, near_plane);

        let (cam_right, cam_up, cam_forward) = self.camera.basis();
        let world_light_dir = if settings.studio_shadows {
            (cam_right * 0.48 + cam_up * 0.64 - cam_forward * 0.60).normalize_or(Vec3::Z)
        } else {
            Vec3::new(0.55, 0.45, 0.70).normalize_or(Vec3::Z)
        };
        let light_dir_view = view
            .transform_vector3(world_light_dir)
            .normalize_or(Vec3::Z);
        let inv_view = view.inverse();
        let (light_view, light_proj, light_vp) =
            compute_studio_light_matrices(self.scene_bounds, world_light_dir);

        let uniforms = Uniforms {
            view: view.to_cols_array_2d(),
            inv_view: inv_view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: vp.to_cols_array_2d(),
            light_view: light_view.to_cols_array_2d(),
            light_proj: light_proj.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            clip_min,
            clip_max,
            light_dir: [light_dir_view.x, light_dir_view.y, light_dir_view.z, 0.0],
            params: [
                settings.render_style as u32 as f32,
                if settings.is_dark { 1.0 } else { 0.0 },
                if settings.cut_housing_only { 1.0 } else { 0.0 },
                0.14,
            ],
            selection_accent: [
                settings.selection_accent[0],
                settings.selection_accent[1],
                settings.selection_accent[2],
                settings.highlighted_part.map_or(-1.0_f32, f32::from),
            ],
            studio_params: [
                if settings.studio_shadows { 1.0 } else { 0.0 },
                0.0018,
                1.0 / (STUDIO_SHADOW_MAP_SIZE as f32),
                1.0,
            ],
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // Calibrated Lattice optical-bench backdrop (`#0B0F14` dark, `#ECF1F6` light),
        // or derived stage color for custom / built-in lumina-ui themes.
        let clear_color = settings
            .clear_color
            .unwrap_or_else(|| crate::theme::LatticeViewportPalette::clear_color(settings.is_dark));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-render-encoder"),
            });

        // Live GPU 64³ multi-scale occupancy volume + per-atom 6-pole Ambient Cube update for
        // Neural Multi-Bounce Cavity AO (0 compute passes on pure camera orbits/zooms; updates
        // live in <1 ms on dynamic part transforms, MD, Sculpt, Factory growth, and cutaways).
        let is_space_fill = settings.render_style == RenderStyle::SpaceFilling;
        let ao_bounds = self
            .scene_bounds
            .map(|b| (b.min.as_vec3(), b.max.as_vec3()));
        let volume_key = crate::cavity_ao::hash_volume_state(
            self.upload_rev,
            &self.cached_part_transforms,
            self.cached_part_transforms.len().min(32),
            clip_min,
            clip_max,
            settings.cut_housing_only,
            self.fluid_site_count,
            is_space_fill,
        );
        self.cavity_ao.prepare_for_frame(
            &self.queue,
            &mut encoder,
            settings.cavity_ao,
            self.atom_count,
            self.fluid_tail_offset,
            self.fluid_site_count,
            is_space_fill,
            ao_bounds,
            clip_min,
            clip_max,
            settings.cut_housing_only,
            volume_key,
        );

        let draw_atom_count = if settings.render_style == RenderStyle::SpaceFilling
            && !cutaway_active
            && self.surface_atom_count > 0
        {
            self.surface_atom_count
        } else {
            self.atom_count
        };

        // Opt-in Studio shadow pass (completely skipped in Interactive default: 0 extra draw calls).
        if settings.studio_shadows {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("eutactic-studio-shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            spass.set_bind_group(0, &self.bind_group, &[]);
            if self.bond_count > 0 {
                spass.set_pipeline(&self.bond_shadow_pipeline);
                spass.draw(0..6, 0..self.bond_count);
            }
            if draw_atom_count > 0 || self.fluid_site_count > 0 {
                spass.set_pipeline(&self.atom_shadow_pipeline);
                if draw_atom_count > 0 {
                    spass.draw(0..6, 0..draw_atom_count);
                }
                if self.fluid_site_count > 0 {
                    let start = self.fluid_tail_offset;
                    spass.draw(0..6, start..(start + self.fluid_site_count));
                }
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("eutactic-impostor-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &self.shadow_bind_group, &[]);
            if self.bond_count > 0 {
                pass.set_pipeline(&self.bond_pipeline);
                pass.draw(0..6, 0..self.bond_count);
            }
            if self.gizmo_arc_count > 0 {
                pass.set_pipeline(&self.gizmo_arc_pipeline);
                pass.draw(0..6, 0..self.gizmo_arc_count);
            }
            if draw_atom_count > 0 || self.fluid_site_count > 0 {
                pass.set_pipeline(&self.atom_pipeline);
                if draw_atom_count > 0 {
                    pass.draw(0..6, 0..draw_atom_count);
                }
                if self.fluid_site_count > 0 {
                    let start = self.fluid_tail_offset;
                    pass.draw(0..6, start..(start + self.fluid_site_count));
                }
            }
        }

        encoder.finish()
    }

    /// Returns cloned `wgpu` device & queue handles for async browser WebGPU path-traced renders.
    #[must_use]
    pub fn device_queue(&self) -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
        (Arc::clone(&self.device), Arc::clone(&self.queue))
    }

    /// Current offscreen viewport width and height in physical pixels.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Invalidates the render-state cache so the next tick re-renders the live viewport.
    pub fn force_dirty(&mut self) {
        self.last_render_key = None;
    }

    /// Current viewport aspect ratio (`width / height`), clamped safely away from zero.
    #[must_use]
    pub fn viewport_aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    /// Number of atoms currently cached for analytical CPU picking.
    #[must_use]
    pub fn cached_atom_count(&self) -> usize {
        self.cached_positions.len()
    }

    /// Builds a tightly bounded world-space 3D spatial grid snapshot of the active scene
    /// (respecting live part transforms, cutaways, hidden parts, and render style) for the
    /// progressive WGSL studio path tracer.
    #[must_use]
    pub fn build_pathtrace_scene(
        &self,
        settings: ViewportSettings,
    ) -> crate::pathtracer::PathTraceScene {
        let near_plane = self.camera.near_plane();
        let (cmin, cmax) = compute_cutaway_clip_bounds(self.scene_bounds, settings, near_plane);
        let cutaway_active = cmin[3] > 0.5;
        let is_space_fill = settings.render_style == RenderStyle::SpaceFilling;
        let roughness = if is_space_fill { 0.30_f32 } else { 0.18_f32 };

        let mut spheres =
            Vec::with_capacity(self.cached_gpu_atoms.len() + self.cached_fluid_atoms.len());
        for atom in self
            .cached_gpu_atoms
            .iter()
            .chain(self.cached_fluid_atoms.iter())
        {
            let r = atom.pos_radius[3];
            if r <= 0.0 {
                continue;
            }
            let raw_p = Vec3::new(atom.pos_radius[0], atom.pos_radius[1], atom.pos_radius[2]);
            let pid = atom.flags[3];
            let world_p = if pid != WORLD_OVERLAY_PART
                && let Some(cols) = self.cached_part_transforms.get(pid as usize)
            {
                glam::Mat4::from_cols_array_2d(cols).transform_point3(raw_p)
            } else {
                raw_p
            };
            let exempt = settings.cut_housing_only && atom.flags[1] != 0;
            if cutaway_active
                && !exempt
                && (world_p.x < cmin[0]
                    || world_p.x > cmax[0]
                    || world_p.y < cmin[1]
                    || world_p.y > cmax[1]
                    || world_p.z < cmin[2]
                    || world_p.z > cmax[2])
            {
                continue;
            }
            let is_interior = atom.flags[2] != 0;
            if is_space_fill
                && atom.flags[0] == 0
                && is_interior
                && (exempt
                    || !cutaway_active
                    || (world_p.x < cmax[0] - 4.0
                        && world_p.y < cmax[1] - 4.0
                        && world_p.z < cmax[2] - 4.0))
            {
                continue;
            }
            spheres.push(crate::pathtracer::RtSphere {
                pos_r: [world_p.x, world_p.y, world_p.z, r],
                color_rough: [
                    crate::pathtracer::srgb_to_linear(atom.color_ao[0]),
                    crate::pathtracer::srgb_to_linear(atom.color_ao[1]),
                    crate::pathtracer::srgb_to_linear(atom.color_ao[2]),
                    roughness,
                ],
            });
        }

        let mut bonds = Vec::new();
        if !is_space_fill {
            bonds.reserve(self.cached_bond_slots.len());
            for (_, _, b) in &self.cached_bond_slots {
                let r = b.a_pos[3];
                if r <= 0.0 || b.part_ids[3] == 1 {
                    continue;
                }
                let pa_raw = Vec3::new(b.a_pos[0], b.a_pos[1], b.a_pos[2]);
                let pb_raw = Vec3::new(b.b_pos[0], b.b_pos[1], b.b_pos[2]);
                let pa = if b.part_ids[0] != WORLD_OVERLAY_PART
                    && let Some(cols) = self.cached_part_transforms.get(b.part_ids[0] as usize)
                {
                    glam::Mat4::from_cols_array_2d(cols).transform_point3(pa_raw)
                } else {
                    pa_raw
                };
                let pb = if b.part_ids[1] != WORLD_OVERLAY_PART
                    && let Some(cols) = self.cached_part_transforms.get(b.part_ids[1] as usize)
                {
                    glam::Mat4::from_cols_array_2d(cols).transform_point3(pb_raw)
                } else {
                    pb_raw
                };
                let mid = (pa + pb) * 0.5;
                let exempt = settings.cut_housing_only && b.color[3] > 0.5;
                if cutaway_active
                    && !exempt
                    && (mid.x < cmin[0]
                        || mid.x > cmax[0]
                        || mid.y < cmin[1]
                        || mid.y > cmax[1]
                        || mid.z < cmin[2]
                        || mid.z > cmax[2])
                {
                    continue;
                }
                bonds.push(crate::pathtracer::RtBond {
                    a_r: [pa.x, pa.y, pa.z, r],
                    b_pad: [pb.x, pb.y, pb.z, 0.0],
                    color_rough: [
                        crate::pathtracer::srgb_to_linear(b.color[0]),
                        crate::pathtracer::srgb_to_linear(b.color[1]),
                        crate::pathtracer::srgb_to_linear(b.color[2]),
                        0.32,
                    ],
                });
            }
        }

        crate::pathtracer::PathTraceScene::build(spheres, bonds)
    }

    /// Builds a [`crate::pathtracer::PathTraceConfig`] matching the active viewport theme backdrop.
    #[must_use]
    pub fn pathtrace_config_for(
        settings: ViewportSettings,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> crate::pathtracer::PathTraceConfig {
        let clear = settings
            .clear_color
            .unwrap_or_else(|| crate::theme::LatticeViewportPalette::clear_color(settings.is_dark));
        crate::pathtracer::PathTraceConfig {
            width,
            height,
            samples_per_pixel,
            samples_per_pass: 4,
            max_bounces: 2,
            is_dark: settings.is_dark,
            backdrop_linear_rgb: [clear.r as f32, clear.g as f32, clear.b as f32],
            floor_enabled: true,
            denoiser: settings.pathtrace_denoiser,
        }
    }

    /// Renders a progressive WGSL path-traced studio still on native desktop GPU, returning
    /// `(width, height, rgba8_bytes)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_studio_still_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let scene = self.build_pathtrace_scene(settings);
        let cam = camera_override.unwrap_or(self.camera);
        let cfg = Self::pathtrace_config_for(settings, width, height, samples_per_pixel);
        let pt = self.pathtracer.get_or_insert_with(|| {
            crate::pathtracer::StudioPathTracer::new(
                Arc::clone(&self.device),
                Arc::clone(&self.queue),
            )
        });
        pt.render_still_rgba(&scene, cam, cfg)
    }

    /// Renders a progressive WGSL path-traced studio still on native desktop GPU and encodes it as PNG.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_studio_still_png(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> Result<Vec<u8>, String> {
        let (w, h, rgba) = self.render_studio_still_rgba(
            settings,
            camera_override,
            width,
            height,
            samples_per_pixel,
        )?;
        encode_rgba8_png(w, h, &rgba)
    }

    /// Renders a single offscreen frame (optionally from an overridden camera viewpoint) at the
    /// active viewport resolution and reads back raw RGBA8 pixels `(width, height, rgba)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        self.capture_view_rgba_sized(settings, camera_override, None)
    }

    /// Renders a single offscreen frame at an optional target `(width, height)` without disturbing
    /// the live `foreign_viewport` texture handle, reading back raw RGBA8 pixels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_rgba_sized(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        target_size: Option<(u32, u32)>,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (staging, width, height, padded_bpr, unpadded_bpr) =
            self.stage_capture_view_rgba(settings, camera_override, target_size)?;

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "GPU readback channel closed unexpectedly.".to_string())?
            .map_err(|e| format!("GPU readback map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("GPU readback range failed: {e}"))?;
        let mut rgba = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..(height as usize) {
            let start = row * (padded_bpr as usize);
            let end = start + (unpadded_bpr as usize);
            if let Some(row_bytes) = mapped.get(start..end) {
                rgba.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok((width, height, rgba))
    }

    /// Prepares an offscreen render + staging readback buffer for `Studio` / `Interactive` capture
    /// (shared by native synchronous and `wasm32` async readback paths).
    pub fn stage_capture_view_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        target_size: Option<(u32, u32)>,
    ) -> Result<(wgpu::Buffer, u32, u32, u32, u32), String> {
        let (width, height) = match target_size {
            Some((w, h)) => (w.clamp(64, 3840), h.clamp(64, 2160)),
            None => (self.width, self.height),
        };
        if width == 0 || height == 0 {
            return Err("Viewport has zero size; cannot capture snapshot.".to_string());
        }

        let use_custom = width != self.width || height != self.height;
        if use_custom {
            let needs_new = self
                .capture_target
                .as_ref()
                .is_none_or(|(cw, ch, _, _, _)| *cw != width || *ch != height);
            if needs_new {
                let (ct, cv, dv) = create_targets(&self.device, width, height);
                self.capture_target = Some((width, height, ct, cv, dv));
            }
        }

        let saved_cam = self.camera;
        if let Some(cam) = camera_override {
            self.camera = cam;
        }
        let mut capture_settings = settings;
        capture_settings.highlighted_part = None;
        let render_cmd = if use_custom && let Some((_, _, _, ref cv, ref dv)) = self.capture_target
        {
            self.render_to_views(capture_settings, width, height, cv, dv)
        } else {
            self.render_to_views(
                capture_settings,
                width,
                height,
                &self.color_view,
                &self.depth_view,
            )
        };
        self.camera = saved_cam;
        // Uniform buffer was updated for capture aspect/camera; ensure live viewport re-renders next frame.
        self.last_render_key = None;

        let unpadded_bpr = width
            .checked_mul(4)
            .ok_or_else(|| "PNG row stride overflow.".to_string())?;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = u64::from(padded_bpr) * u64::from(height);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-png-readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let src_tex = if use_custom && let Some((_, _, ref ct, _, _)) = self.capture_target {
            ct
        } else {
            &self.color_texture
        };

        let mut copy_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-png-copy-encoder"),
            });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit([render_cmd, copy_enc.finish()]);
        Ok((staging, width, height, padded_bpr, unpadded_bpr))
    }

    /// Asynchronously reads back a staged `Studio` / `Interactive` frame on `wasm32` WebGPU.
    #[cfg(target_arch = "wasm32")]
    pub async fn readback_staged_rgba_async(
        device: Arc<wgpu::Device>,
        staging: wgpu::Buffer,
        width: u32,
        height: u32,
        padded_bpr: u32,
        unpadded_bpr: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        use std::cell::RefCell;
        use std::future::Future;
        use std::pin::Pin;
        use std::rc::Rc;
        use std::task::{Context, Poll, Waker};

        type Slot = Rc<RefCell<(Option<Result<(), wgpu::BufferAsyncError>>, Option<Waker>)>>;
        struct MapFuture(Slot);
        impl Future for MapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                let mut slot = self.0.borrow_mut();
                if let Some(res) = slot.0.take() {
                    Poll::Ready(res)
                } else {
                    slot.1 = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        let slice = staging.slice(..);
        let slot: Slot = Rc::new(RefCell::new((None, None)));
        let cb_slot = Rc::clone(&slot);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut s = cb_slot.borrow_mut();
            s.0 = Some(res);
            if let Some(waker) = s.1.take() {
                waker.wake();
            }
        });
        let _ = device.poll(wgpu::PollType::Poll);
        MapFuture(slot)
            .await
            .map_err(|e| format!("WebGPU readback map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("WebGPU readback range failed: {e}"))?;
        let mut rgba = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..(height as usize) {
            let start = row * (padded_bpr as usize);
            let end = start + (unpadded_bpr as usize);
            if let Some(row_bytes) = mapped.get(start..end) {
                rgba.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok((width, height, rgba))
    }

    /// Renders a single offscreen frame (optionally from an overridden camera viewpoint) and reads
    /// back the GPU color target as a spec-compliant RGBA8 PNG byte buffer for Engineering Review Packages.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_png(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
    ) -> Result<Vec<u8>, String> {
        let (width, height, rgba) = self.capture_view_rgba(settings, camera_override)?;
        encode_rgba8_png(width, height, &rgba)
    }

    /// Analytical ray–sphere picking against all visible, non-clipped atoms (works identically on native & WebGPU).
    #[must_use]
    pub fn pick_atom_at_uv(&self, u: f32, v: f32, settings: ViewportSettings) -> Option<usize> {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let (ray_o, ray_d) = self.camera.ray_from_uv(u, v, aspect);
        let mut best_t = f32::INFINITY;
        let mut best_idx = None;

        let cutaway_active =
            settings.slice_x < 0.999 || settings.slice_y < 0.999 || settings.slice_z < 0.999;
        let clip_max = if cutaway_active {
            let (_, cmax) = compute_cutaway_clip_bounds(self.scene_bounds, settings, 0.1);
            Some(Vec3::new(cmax[0], cmax[1], cmax[2]))
        } else {
            None
        };

        for (idx, (&rest_center, &radius)) in self
            .cached_positions
            .iter()
            .zip(self.cached_radii.iter())
            .enumerate()
        {
            if radius <= 0.0 {
                continue;
            }
            let pid = self
                .cached_part_ids
                .get(idx)
                .map_or(0usize, |&p| usize::from(p));
            let center = if let Some(cols) = self.cached_part_transforms.get(pid) {
                glam::Mat4::from_cols_array_2d(cols).transform_point3(rest_center)
            } else {
                rest_center
            };
            if let Some(cmax) = clip_max {
                let exempt = settings.cut_housing_only
                    && self.cached_cut_exempt.get(idx).copied().unwrap_or(false);
                if !exempt && (center.x > cmax.x || center.y > cmax.y || center.z > cmax.z) {
                    continue;
                }
            }
            let oc = center - ray_o;
            let b = oc.dot(ray_d);
            if b <= 0.0 || b >= best_t {
                continue;
            }
            let d2 = oc.length_squared() - b * b;
            let r2 = (radius * 1.15) * (radius * 1.15);
            if d2 <= r2 {
                let t = b - (r2 - d2).sqrt();
                if t > 0.0 && t < best_t {
                    best_t = t;
                    best_idx = Some(idx);
                }
            }
        }
        best_idx
    }

    /// Ray-picks the interactive 3D Part Transform Gizmo handle (`X`, `Y`, or `Z`) at normalized
    /// viewport UV `(u, v)` so dragging a handle moves/rotates the selected part instead of orbiting.
    #[must_use]
    pub fn pick_transform_gizmo_axis(
        &self,
        u: f32,
        v: f32,
        origin: Vec3,
        scale: f32,
        mode: TransformGizmoMode,
    ) -> Option<TransformGizmoAxis> {
        if !matches!(
            mode,
            TransformGizmoMode::Translate | TransformGizmoMode::Rotate
        ) || self.width == 0
            || self.height == 0
        {
            return None;
        }
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let (ro, rd) = self.camera.ray_from_uv(u, v, aspect);
        let s = scale.clamp(8.0, 72.0);
        let mut best: Option<(TransformGizmoAxis, f32)> = None;

        match mode {
            TransformGizmoMode::Off
            | TransformGizmoMode::Sculpt
            | TransformGizmoMode::Draw
            | TransformGizmoMode::ShapeFill
            | TransformGizmoMode::BoxSelect => None,
            TransformGizmoMode::Translate => {
                let hit_tol = (s * 0.16).max(1.4);
                for axis in TransformGizmoAxis::ALL {
                    let dir = axis.unit_dir();
                    let p0 = origin;
                    let p1 = origin + dir * s;
                    let (dist, ray_t) = ray_segment_distance(ro, rd, p0, p1);
                    if ray_t > 0.0 && dist <= hit_tol && best.is_none_or(|(_, bt)| ray_t < bt) {
                        best = Some((axis, ray_t));
                    }
                }
                best.map(|(a, _)| a)
            }
            TransformGizmoMode::Rotate => {
                let ring_r = s * 0.92;
                let hit_tol = (ring_r * 0.22).max(1.3);
                for axis in TransformGizmoAxis::ALL {
                    let n = axis.unit_dir();
                    let denom = rd.dot(n);
                    if denom.abs() < 1.0e-4 {
                        continue;
                    }
                    let ray_t = (origin - ro).dot(n) / denom;
                    if ray_t <= 0.0 {
                        continue;
                    }
                    let hit_p = ro + rd * ray_t;
                    let radial_err = ((hit_p - origin).length() - ring_r).abs();
                    if radial_err <= hit_tol && best.is_none_or(|(_, bt)| ray_t < bt) {
                        best = Some((axis, ray_t));
                    }
                }
                best.map(|(a, _)| a)
            }
        }
    }

    /// Projects a viewport pointer drag from `(u0, v0)` to `(u1, v1)` onto the 3D world line
    /// passing through `origin` along `axis`, returning the exact signed displacement in Ångströms.
    #[must_use]
    pub fn gizmo_axis_drag_delta_a(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        origin: Vec3,
        axis: TransformGizmoAxis,
    ) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let dir = axis.unit_dir();
        let (ro0, rd0) = self.camera.ray_from_uv(u0, v0, aspect);
        let (ro1, rd1) = self.camera.ray_from_uv(u1, v1, aspect);
        let t0 = closest_axis_param_to_ray(origin, dir, ro0, rd0);
        let t1 = closest_axis_param_to_ray(origin, dir, ro1, rd1);
        (t1 - t0).clamp(-40.0, 40.0)
    }

    /// Ray-picks one of the 7 interactive handles (`Center`, `±X`, `±Y`, `±Z`) on a 3D Box /
    /// Cylinder / Sphere reference wireframe at normalized viewport UV `(u, v)`.
    #[must_use]
    pub fn pick_shape_fill_handle(
        &self,
        u: f32,
        v: f32,
        overlay: &ShapeFillOverlay,
    ) -> Option<ShapeFillHandle> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let (ro, rd) = self.camera.ray_from_uv(u, v, aspect);
        let max_h = overlay.half_extents.max_element().max(3.0);
        let pick_r = (max_h * 0.14).clamp(0.95, 2.4);
        let mut best: Option<(ShapeFillHandle, f32)> = None;
        for handle in ShapeFillHandle::ALL {
            let center = handle.world_pos(overlay);
            let oc = ro - center;
            let b = oc.dot(rd);
            let c = oc.length_squared() - pick_r * pick_r;
            let disc = b * b - c;
            if disc >= 0.0 {
                let t = -b - disc.sqrt();
                if t > 0.0 && best.is_none_or(|(_, bt)| t < bt) {
                    best = Some((handle, t));
                }
            }
        }
        best.map(|(h, _)| h)
    }

    /// Returns all visible atom indices whose projected screen UV falls inside the 2D drag marquee
    /// rectangle spanning `(u0, v0)..(u1, v1)`.
    #[must_use]
    pub fn pick_atoms_in_marquee(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        settings: ViewportSettings,
    ) -> Vec<usize> {
        if self.width == 0 || self.height == 0 {
            return Vec::new();
        }
        let min_u = u0.min(u1);
        let max_u = u0.max(u1);
        let min_v = v0.min(v1);
        let max_v = v0.max(v1);
        let aspect = self.viewport_aspect();
        let clip_max = self.scene_bounds.map(|bb| {
            let min = Vec3::new(bb.min.x as f32, bb.min.y as f32, bb.min.z as f32);
            let max = Vec3::new(bb.max.x as f32, bb.max.y as f32, bb.max.z as f32);
            let span = (max - min).max(Vec3::splat(1.0));
            Vec3::new(
                if settings.slice_x < 0.999 {
                    min.x + span.x * settings.slice_x
                } else {
                    f32::INFINITY
                },
                if settings.slice_y < 0.999 {
                    min.y + span.y * settings.slice_y
                } else {
                    f32::INFINITY
                },
                if settings.slice_z < 0.999 {
                    min.z + span.z * settings.slice_z
                } else {
                    f32::INFINITY
                },
            )
        });
        let mut hits = Vec::new();
        for (idx, &pos) in self.cached_positions.iter().enumerate() {
            let rad = self.cached_radii.get(idx).copied().unwrap_or(0.0);
            if rad <= 0.0 {
                continue;
            }
            let cut_exempt = self.cached_cut_exempt.get(idx).copied().unwrap_or(false);
            if let Some(cmax) = clip_max
                && !(settings.cut_housing_only && cut_exempt)
                && (pos.x > cmax.x || pos.y > cmax.y || pos.z > cmax.z)
            {
                continue;
            }
            if let Some([pu, pv]) = self.camera.project_to_uv(pos, aspect)
                && pu >= min_u
                && pu <= max_u
                && pv >= min_v
                && pv <= max_v
            {
                hits.push(idx);
            }
        }
        hits
    }
}

fn closest_axis_param_to_ray(origin: Vec3, axis_dir: Vec3, ro: Vec3, rd: Vec3) -> f32 {
    let w0 = origin - ro;
    let b = axis_dir.dot(rd);
    let d = axis_dir.dot(w0);
    let e = rd.dot(w0);
    let denom = 1.0 - b * b;
    if denom.abs() < 1.0e-5 {
        return 0.0;
    }
    (b * e - d) / denom
}

fn ray_segment_distance(ro: Vec3, rd: Vec3, p0: Vec3, p1: Vec3) -> (f32, f32) {
    let seg = p1 - p0;
    let seg_len_sq = seg.length_squared().max(1.0e-6);
    let seg_dir = seg / seg_len_sq.sqrt();
    let s_raw = closest_axis_param_to_ray(p0, seg_dir, ro, rd);
    let s = s_raw.clamp(0.0, seg_len_sq.sqrt());
    let q_seg = p0 + seg_dir * s;
    let ray_t = (q_seg - ro).dot(rd).max(0.0);
    let q_ray = ro + rd * ray_t;
    ((q_seg - q_ray).length(), ray_t)
}

fn part_palette(part_id: u16) -> [f32; 3] {
    match part_id % 6 {
        0 => [0.38, 0.56, 0.74],
        1 => [0.84, 0.62, 0.28],
        2 => [0.36, 0.68, 0.50],
        3 => [0.76, 0.42, 0.48],
        4 => [0.58, 0.48, 0.78],
        _ => [0.66, 0.64, 0.58],
    }
}

/// Appends a solid analytical ray-traced 3D machined cone arrowhead (`part_ids.w = 1`) from
/// circular base center `base` (radius `base_radius`) to sharp apex `tip`.
fn push_cone_arrowhead(
    gpu_bonds: &mut Vec<GpuBond>,
    base: Vec3,
    tip: Vec3,
    base_radius: f32,
    color: [f32; 4],
    brightness: f32,
) {
    gpu_bonds.push(GpuBond {
        a_pos: [base.x, base.y, base.z, base_radius],
        b_pos: [tip.x, tip.y, tip.z, brightness],
        color,
        part_ids: [WORLD_OVERLAY_PART, WORLD_OVERLAY_PART, 0, BOND_SHAPE_CONE],
    });
}

fn push_overlay_capsule(
    gpu_bonds: &mut Vec<GpuBond>,
    a: Vec3,
    b: Vec3,
    radius: f32,
    color: [f32; 4],
    brightness: f32,
) {
    gpu_bonds.push(GpuBond {
        a_pos: [a.x, a.y, a.z, radius],
        b_pos: [b.x, b.y, b.z, brightness],
        color,
        part_ids: [
            WORLD_OVERLAY_PART,
            WORLD_OVERLAY_PART,
            0,
            BOND_SHAPE_CAPSULE,
        ],
    });
}

#[allow(clippy::too_many_arguments)]
fn push_gizmo_arc(
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    center: Vec3,
    axis: Vec3,
    mid_dir: Vec3,
    major_r: f32,
    minor_r: f32,
    half_angle_rad: f32,
    color: [f32; 4],
    brightness: f32,
) {
    let ax = axis.normalize_or(Vec3::Z);
    // Project `mid_dir` strictly orthogonal to `ax` so the shader's local frame is exact.
    let mut u = mid_dir - ax * mid_dir.dot(ax);
    if u.length_squared() < 1e-8 {
        let ref_v = if ax.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        u = ax.cross(ref_v);
    }
    let u = u.normalize_or(Vec3::X);
    gizmo_arcs.push(GpuGizmoArc {
        center_major_r: [center.x, center.y, center.z, major_r],
        axis_minor_r: [ax.x, ax.y, ax.z, minor_r],
        mid_dir_half_angle: [
            u.x,
            u.y,
            u.z,
            half_angle_rad.clamp(0.01, std::f32::consts::PI),
        ],
        color: [
            color[0] * brightness,
            color[1] * brightness,
            color[2] * brightness,
            1.0,
        ],
    });
}

#[allow(clippy::too_many_arguments)]
fn push_gizmo_ring(
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f32,
    minor_r: f32,
    color: [f32; 4],
    brightness: f32,
) {
    push_gizmo_arc(
        gizmo_arcs,
        center,
        axis,
        ref_dir,
        major_r,
        minor_r,
        std::f32::consts::PI,
        color,
        brightness,
    );
}

/// Appends exact analytical 3D torus arcs, capsules, and machined cones for actively driven
/// machine joints and anchored / carbon-locked parts in `Simulate`.
fn append_joint_drive_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    drives: &[JointDriveOverlay],
) {
    for d in drives {
        let axis = d.dir.normalize_or(Vec3::Z);
        let sign = if d.direction_sign < 0.0 { -1.0 } else { 1.0 };
        let r = d.radius.clamp(4.0, 40.0);
        let tube_r = (r * 0.040).clamp(0.14, 0.62);
        // Optical Interferometer Teal blended toward warm amber at high drive intensity.
        let t = d.intensity.clamp(0.0, 1.0);
        let col = [
            0.22 + (0.96 - 0.22) * t * 0.65,
            0.84 + (0.72 - 0.84) * t * 0.65,
            0.88 + (0.20 - 0.88) * t * 0.65,
            1.0,
        ];

        let ref_v = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u = axis.cross(ref_v).normalize_or(Vec3::Y);
        let v = axis.cross(u).normalize_or(Vec3::X);

        match d.kind {
            DriveOverlayKind::RotaryMotor => {
                // Machined analytical axial spindle + two symmetric 115° exact analytical torus
                // arcs terminating flush into solid analytical 3D cone arrowheads.
                let arc_span = 2.0_f32;
                let half_ang = arc_span * 0.5;
                let head_len = (r * 0.26).clamp(1.5, 5.8);
                let head_r = (tube_r * 2.65).max(head_len * 0.30);
                let spindle_r = (tube_r * 0.48).max(0.09);
                let sp0 = d.origin - axis * (r * 0.32);
                let sp1 = d.origin + axis * (r * 0.32);
                push_overlay_capsule(gpu_bonds, sp0, sp1, spindle_r, col, 0.72);
                for arc_idx in 0..2 {
                    let base_ang = (arc_idx as f32) * std::f32::consts::PI;
                    let mid_ang = base_ang + sign * half_ang;
                    let mid_dir = (u * mid_ang.cos() + v * mid_ang.sin()).normalize_or(u);
                    push_gizmo_arc(
                        gizmo_arcs, d.origin, axis, mid_dir, r, tube_r, half_ang, col, 0.98,
                    );
                    let tip_ang = base_ang + sign * arc_span;
                    let radial = (u * tip_ang.cos() + v * tip_ang.sin()).normalize_or(u);
                    let tangent = (axis.cross(radial) * sign).normalize_or(v);
                    let arc_end = d.origin + radial * r;
                    let cone_base = arc_end - tangent * (head_len * 0.14);
                    let cone_tip = cone_base + tangent * head_len;
                    push_cone_arrowhead(gpu_bonds, cone_base, cone_tip, head_r, col, 1.0);
                }
            }
            DriveOverlayKind::LinearActuator => {
                // Analytical 3D capsule axial thrust shaft + flush solid machined cone arrowhead.
                let dir_s = axis * sign;
                let head_len = (r * 0.30).clamp(1.6, 6.2);
                let head_r = (tube_r * 2.75).max(head_len * 0.30);
                let p0 = d.origin - dir_s * (r * 0.65);
                let p1 = d.origin + dir_s * (r * 0.85);
                let shaft_end = p1 - dir_s * (head_len * 0.85);
                push_overlay_capsule(gpu_bonds, p0, shaft_end, tube_r * 1.08, col, 1.0);
                push_cone_arrowhead(gpu_bonds, p1 - dir_s * head_len, p1, head_r, col, 1.0);
            }
            DriveOverlayKind::AnchorPin | DriveOverlayKind::CarbonLockAnchor => {
                // Machined analytical optical-bench clamp collar + tapered seat cone + anchor pin.
                // Carbon-lock anchors carry a distinct concentric double-collar silhouette.
                let is_c_lock = d.kind == DriveOverlayKind::CarbonLockAnchor;
                let anchor_col = if is_c_lock {
                    [0.28, 0.86, 0.96, 1.0]
                } else {
                    [0.66, 0.56, 0.96, 1.0]
                };
                let pin_r = (r * 0.20).clamp(1.6, 4.2);
                let pin_tube = (pin_r * 0.135).clamp(0.14, 0.34);
                push_gizmo_ring(
                    gizmo_arcs, d.origin, axis, u, pin_r, pin_tube, anchor_col, 0.96,
                );
                if is_c_lock {
                    push_gizmo_ring(
                        gizmo_arcs,
                        d.origin + axis * (pin_tube * 0.55),
                        axis,
                        u,
                        pin_r * 0.56,
                        pin_tube * 0.82,
                        anchor_col,
                        1.0,
                    );
                }
                let seat_tip = d.origin - axis * (pin_r * 0.55);
                let seat_base = d.origin + axis * (pin_r * 0.10);
                push_cone_arrowhead(
                    gpu_bonds,
                    seat_base,
                    seat_tip,
                    pin_tube * 2.15,
                    anchor_col,
                    0.92,
                );
                let stem_bot = d.origin;
                let stem_top = d.origin + axis * (pin_r * 1.18);
                push_overlay_capsule(
                    gpu_bonds,
                    stem_bot,
                    stem_top,
                    pin_tube * 1.15,
                    anchor_col,
                    0.98,
                );
                if !is_c_lock {
                    push_gizmo_ring(
                        gizmo_arcs,
                        stem_top,
                        axis,
                        u,
                        pin_r * 0.34,
                        pin_tube * 0.80,
                        anchor_col,
                        1.0,
                    );
                }
            }
        }
    }
}

/// Appends an analytical 5-axis tooltip approach cone (colored by accessibility status) and a
/// 3-plane orthogonal 300 K thermal jitter sphere around the target site for `Place` mode.
fn append_approach_cone_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    cone: ApproachConeOverlay,
) {
    let dir = cone.approach_dir.normalize_or(Vec3::Z);
    let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u = dir.cross(ref_v).normalize_or(Vec3::Y);
    let v = dir.cross(u).normalize_or(Vec3::X);

    let cone_col = match cone.status {
        eutactic_core::DfmSiteStatus::Clear => [0.18, 0.92, 0.58, 1.0],
        eutactic_core::DfmSiteStatus::Tight => [0.96, 0.72, 0.20, 1.0],
        eutactic_core::DfmSiteStatus::Blocked => [0.96, 0.30, 0.24, 1.0],
        eutactic_core::DfmSiteStatus::Interior => [0.62, 0.74, 0.88, 1.0],
    };
    let jitter_col = if cone.jitter_radius_a > 0.60 {
        [0.98, 0.42, 0.24, 1.0]
    } else {
        [0.24, 0.86, 0.94, 1.0]
    };

    let standoff = cone.standoff_a.clamp(1.2, 4.0);
    let cone_len = 8.5_f32;
    let half_ang = cone.half_angle_rad.clamp(0.18, 0.78);
    let apex = cone.site_pos + dir * standoff;
    let top_center = apex + dir * cone_len;
    let top_r = (cone_len * half_ang.tan()).clamp(1.2, 6.5);
    let mid_center = apex + dir * (cone_len * 0.45);
    let mid_r = (cone_len * 0.45 * half_ang.tan()).clamp(0.65, 3.2);
    let tube_r = 0.085_f32;

    // 1. Central approach vector capsule from top down to reactive standoff apex + machined cone.
    let head_len = 1.05_f32;
    let head_r = 0.36_f32;
    let rod_end = apex + dir * (head_len * 0.85);
    push_overlay_capsule(gpu_bonds, top_center, rod_end, tube_r * 1.2, cone_col, 1.0);
    push_cone_arrowhead(
        gpu_bonds,
        apex + dir * head_len,
        apex,
        head_r,
        cone_col,
        1.0,
    );

    // 2. Analytical 5-axis tooltip steric envelope: top/mid torus rings and 4 capsule rays.
    for (center, radius, r_scale) in [(top_center, top_r, 0.95), (mid_center, mid_r, 0.75)] {
        push_gizmo_ring(
            gizmo_arcs,
            center,
            dir,
            u,
            radius,
            tube_r * r_scale,
            cone_col,
            0.92,
        );
    }
    for k in 0..4 {
        let ang = (k as f32) * std::f32::consts::FRAC_PI_2;
        let rim = top_center + (u * ang.cos() + v * ang.sin()) * top_r;
        push_overlay_capsule(gpu_bonds, apex, rim, tube_r * 0.85, cone_col, 0.90);
    }

    // 3. 3-plane orthogonal 300 K thermal jitter sphere centered at the target surface atom.
    // Enforce a minimum visual ring radius of 0.45 Å so stiff 14.7 pm (0.147 Å) jitter remains
    // legible around the atom's vdW surface while degraded >2 Å jitter dramatically balloons out.
    let jr = cone.jitter_radius_a.clamp(0.45, 3.8);
    let j_tube = 0.065_f32;
    for (ring_axis, ring_ref) in [(dir, u), (v, u), (u, v)] {
        push_gizmo_ring(
            gizmo_arcs,
            cone.site_pos,
            ring_axis,
            ring_ref,
            jr,
            j_tube,
            jitter_col,
            0.90,
        );
    }
}

/// Appends crisp RGB `X / Y / Z` translation arrows (analytical capsules + solid machined 3D cones)
/// or exact analytical orthogonal rotation rings for the interactive 3D Part Transform Gizmo.
fn append_transform_gizmo_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    gizmo: TransformGizmoOverlay,
) {
    let s = gizmo.scale.clamp(8.0, 72.0);
    let tube_r = (s * 0.028).clamp(0.14, 0.50);
    let gold = [0.98, 0.84, 0.24, 1.0];

    for axis in TransformGizmoAxis::ALL {
        let dir = axis.unit_dir();
        let is_active = gizmo.active_axis == Some(axis);
        let col = if is_active {
            gold
        } else {
            match axis {
                TransformGizmoAxis::X => [0.95, 0.34, 0.30, 1.0],
                TransformGizmoAxis::Y => [0.26, 0.88, 0.48, 1.0],
                TransformGizmoAxis::Z => [0.30, 0.62, 0.98, 1.0],
            }
        };
        let r = if is_active { tube_r * 1.40 } else { tube_r };
        let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u = dir.cross(ref_v).normalize_or(Vec3::Y);

        match gizmo.mode {
            TransformGizmoMode::Off
            | TransformGizmoMode::Sculpt
            | TransformGizmoMode::Draw
            | TransformGizmoMode::ShapeFill
            | TransformGizmoMode::BoxSelect => {}
            TransformGizmoMode::Translate => {
                let tip = gizmo.origin + dir * s;
                let head_len = (s * 0.25).clamp(2.0, 7.2);
                let head_r = (r * 2.85).max(head_len * 0.30);
                let shaft_end = tip - dir * (head_len * 0.85);
                push_overlay_capsule(gpu_bonds, gizmo.origin, shaft_end, r, col, 1.0);
                push_cone_arrowhead(gpu_bonds, tip - dir * head_len, tip, head_r, col, 1.0);
            }
            TransformGizmoMode::Rotate => {
                let ring_r = s * 0.92;
                push_gizmo_ring(
                    gizmo_arcs,
                    gizmo.origin,
                    dir,
                    u,
                    ring_r,
                    r * 0.88,
                    col,
                    0.96,
                );
            }
        }
    }
}

/// Returns the exact world-space rendered sphere radius (`Å`) of `elem` under `style`.
#[inline]
fn rendered_atom_radius(elem: Element, style: RenderStyle) -> f32 {
    match style {
        RenderStyle::SpaceFilling => elem.vdw_radius_angstrom() as f32,
        RenderStyle::BallAndStick => elem.display_radius_angstrom(),
        RenderStyle::CovalentLattice => 0.21,
    }
}

/// Appends exact analytical 3D capsule struts and machined torus-arc snap halo rings for the
/// live Freehand Atom & Bond Draw ghost preview (`WORLD_OVERLAY_PART`).
///
/// In [`RenderStyle::SpaceFilling`], target reticles are placed on a constant-radius spherical
/// latitude ring (`R_surf = R_vdw + 0.90 * tube_r`) hugging the exposed curved dome of the hovered
/// atom so they never sink into large vdW spheres or get buried by neighboring atoms.
fn append_freehand_ghost_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    ghost: &FreehandGhostOverlay,
    render_style: RenderStyle,
) {
    let reticle_col = [0.26, 0.94, 0.98, 1.0];

    if render_style == RenderStyle::SpaceFilling
        && let Some(anchor) = ghost.hovered_anchor
    {
        let r_hov = rendered_atom_radius(anchor.element, render_style);
        let axis = anchor.outward_dir.normalize_or(Vec3::Z);
        let ref_v = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u = axis.cross(ref_v).normalize_or(Vec3::Y);

        // Exact spherical-dome crown collar: every point on the torus centerline lies at constant
        // distance `r_surf = r_hov + 0.90 * tube_r` from `anchor.center`, hugging the curved vdW
        // surface cleanly at polar latitude θ = 36° above adjacent vdW neighbors.
        let tube_r = (r_hov * 0.055).clamp(0.055, 0.095);
        let r_surf = r_hov + tube_r * 0.90;
        let theta = 36.0_f32.to_radians();
        let crown_center = anchor.center + axis * (r_surf * theta.cos());
        let crown_major_r = r_surf * theta.sin();
        push_gizmo_ring(
            gizmo_arcs,
            crown_center,
            axis,
            u,
            crown_major_r,
            tube_r,
            reticle_col,
            1.0,
        );

        // Connect the curved dome pole outward to the floating ghost preview bead.
        if let Some(&(_, elem, _)) = ghost.ghost_atoms.iter().find(|&&(_, _, p)| p) {
            let bead_r = (elem.display_radius_angstrom() * 0.95).clamp(0.38, 0.62);
            let stalk_start = anchor.center + axis * (r_hov - 0.06);
            let stalk_end = anchor.center + axis * (r_hov + bead_r + 0.22);
            push_overlay_capsule(
                gpu_bonds,
                stalk_start,
                stalk_end,
                0.115,
                [0.24, 0.92, 0.96, 1.0],
                1.0,
            );
        }
    } else {
        for &(p0, p1, is_primary) in &ghost.ghost_bonds {
            let col = if is_primary {
                [0.24, 0.92, 0.96, 1.0]
            } else {
                [0.24, 0.74, 0.84, 1.0]
            };
            let rad = if is_primary { 0.145 } else { 0.095 };
            let brightness = if is_primary { 1.0 } else { 0.86 };
            push_overlay_capsule(gpu_bonds, p0, p1, rad, col, brightness);
        }

        for &(pos, elem, is_primary) in &ghost.ghost_atoms {
            if !is_primary {
                continue;
            }
            // Orient the snap reticle perpendicular to the primary ghost bond when attached to an
            // existing valence site, or horizontal on the working plane for free-space placement.
            let mut axis = Vec3::Z;
            for &(p0, p1, _) in &ghost.ghost_bonds {
                if (p1 - pos).length_squared() < 1e-4 {
                    axis = (p1 - p0).normalize_or(Vec3::Z);
                    break;
                }
                if (p0 - pos).length_squared() < 1e-4 {
                    axis = (p0 - p1).normalize_or(Vec3::Z);
                    break;
                }
            }
            let ref_v = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let u = axis.cross(ref_v).normalize_or(Vec3::Y);
            let sphere_r = (elem.display_radius_angstrom() * 0.92).max(0.42);
            let ring_r = sphere_r + 0.24;
            push_gizmo_ring(gizmo_arcs, pos, axis, u, ring_r, 0.055, reticle_col, 1.0);
        }
    }

    if let Some(anchor) = ghost.erase_target {
        let crimson = [0.98, 0.28, 0.24, 1.0];
        let atom_r = rendered_atom_radius(anchor.element, render_style);
        if render_style == RenderStyle::SpaceFilling {
            let axis = anchor.outward_dir.normalize_or(Vec3::Z);
            let ref_v = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let u = axis.cross(ref_v).normalize_or(Vec3::Y);
            let tube_r = (atom_r * 0.062).clamp(0.06, 0.105);
            let r_surf = atom_r + tube_r * 0.95;
            for (deg, t_scale) in [(44.0_f32, 1.0_f32), (18.0_f32, 0.85_f32)] {
                let th = deg.to_radians();
                push_gizmo_ring(
                    gizmo_arcs,
                    anchor.center + axis * (r_surf * th.cos()),
                    axis,
                    u,
                    r_surf * th.sin(),
                    tube_r * t_scale,
                    crimson,
                    1.0,
                );
            }
        } else {
            let ring_r = atom_r.max(0.42) + 0.26;
            for (ring_axis, ring_ref) in [(Vec3::Z, Vec3::X), (Vec3::X, Vec3::Y)] {
                push_gizmo_ring(
                    gizmo_arcs,
                    anchor.center,
                    ring_axis,
                    ring_ref,
                    ring_r,
                    0.065,
                    crimson,
                    1.0,
                );
            }
        }
    }
}

/// Appends exact analytical 3D capsule edges, torus rings, machined handle collars, and active
/// face pull cones for the interactive Box / Cylinder / Sphere crystal fill or carve volume
/// (`WORLD_OVERLAY_PART`, zero polygonized segments or billboard miter seams).
fn append_shape_fill_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    sf: &ShapeFillOverlay,
) {
    let c = sf.center;
    let h = Vec3::new(
        sf.half_extents.x.abs().max(1.5),
        sf.half_extents.y.abs().max(1.5),
        sf.half_extents.z.abs().max(1.5),
    );
    let max_h = h.max_element();
    let wire_r = (max_h * 0.016).clamp(0.10, 0.28);
    let col = match sf.mode {
        eutactic_cad::ShapeFillMode::SolidCrystal => [0.22, 0.82, 0.92, 1.0],
        eutactic_cad::ShapeFillMode::HollowShell => [0.24, 0.90, 0.62, 1.0],
        eutactic_cad::ShapeFillMode::CarveFromSelected => [0.96, 0.42, 0.36, 1.0],
    };

    match sf.kind {
        eutactic_cad::ShapeFillKind::Box => {
            let corners = [
                c + Vec3::new(-h.x, -h.y, -h.z),
                c + Vec3::new(h.x, -h.y, -h.z),
                c + Vec3::new(h.x, h.y, -h.z),
                c + Vec3::new(-h.x, h.y, -h.z),
                c + Vec3::new(-h.x, -h.y, h.z),
                c + Vec3::new(h.x, -h.y, h.z),
                c + Vec3::new(h.x, h.y, h.z),
                c + Vec3::new(-h.x, h.y, h.z),
            ];
            let edges = [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ];
            for (i, j) in edges {
                push_overlay_capsule(gpu_bonds, corners[i], corners[j], wire_r, col, 0.96);
            }
        }
        eutactic_cad::ShapeFillKind::Cylinder => {
            let r = h.x.max(h.y);
            // 3 exact analytical torus rings (top, mid, bottom) — zero polygonization at any zoom.
            for (z_off, rad_scale, brightness) in [
                (-h.z, 1.0_f32, 0.96_f32),
                (0.0, 0.72, 0.84),
                (h.z, 1.0, 0.96),
            ] {
                push_gizmo_ring(
                    gizmo_arcs,
                    c + Vec3::new(0.0, 0.0, z_off),
                    Vec3::Z,
                    Vec3::X,
                    r,
                    wire_r * rad_scale,
                    col,
                    brightness,
                );
            }
            for k in 0..4usize {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_2;
                let rx = r * ang.cos();
                let ry = r * ang.sin();
                push_overlay_capsule(
                    gpu_bonds,
                    c + Vec3::new(rx, ry, -h.z),
                    c + Vec3::new(rx, ry, h.z),
                    wire_r,
                    col,
                    0.94,
                );
            }
        }
        eutactic_cad::ShapeFillKind::Sphere => {
            let r = h.x.max(h.y).max(h.z);
            // 3 exact orthogonal analytical great-circle torus rings (3 GPU instances total).
            for (ring_axis, ring_ref) in
                [(Vec3::Z, Vec3::X), (Vec3::Y, Vec3::X), (Vec3::X, Vec3::Y)]
            {
                push_gizmo_ring(gizmo_arcs, c, ring_axis, ring_ref, r, wire_r, col, 0.96);
            }
        }
    }

    // In `HollowShell` mode, render an exact inner analytical cavity wireframe matching
    // `ShapeFillSpec::to_recipe_volume()` so users see wall thickness live before filling.
    if sf.mode == eutactic_cad::ShapeFillMode::HollowShell {
        let w = sf.wall_thickness_a.clamp(2.2, 30.0);
        let inner_r = (wire_r * 0.62).max(0.065);
        let inner_col = [0.30, 0.98, 0.76, 1.0];
        match sf.kind {
            eutactic_cad::ShapeFillKind::Box if h.x > w + 1.0 && h.y > w + 1.0 && h.z > w + 1.0 => {
                let ih = h - Vec3::splat(w);
                let ic = [
                    c + Vec3::new(-ih.x, -ih.y, -ih.z),
                    c + Vec3::new(ih.x, -ih.y, -ih.z),
                    c + Vec3::new(ih.x, ih.y, -ih.z),
                    c + Vec3::new(-ih.x, ih.y, -ih.z),
                    c + Vec3::new(-ih.x, -ih.y, ih.z),
                    c + Vec3::new(ih.x, -ih.y, ih.z),
                    c + Vec3::new(ih.x, ih.y, ih.z),
                    c + Vec3::new(-ih.x, ih.y, ih.z),
                ];
                for (i, j) in [
                    (0, 1),
                    (1, 2),
                    (2, 3),
                    (3, 0),
                    (4, 5),
                    (5, 6),
                    (6, 7),
                    (7, 4),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ] {
                    push_overlay_capsule(gpu_bonds, ic[i], ic[j], inner_r, inner_col, 0.66);
                }
            }
            eutactic_cad::ShapeFillKind::Cylinder if h.x.max(h.y) > w + 1.0 && h.z > w + 1.0 => {
                let ir = h.x.max(h.y) - w;
                let ihz = h.z - w;
                for z_off in [-ihz, ihz] {
                    push_gizmo_ring(
                        gizmo_arcs,
                        c + Vec3::new(0.0, 0.0, z_off),
                        Vec3::Z,
                        Vec3::X,
                        ir,
                        inner_r,
                        inner_col,
                        0.68,
                    );
                }
                for k in 0..4usize {
                    let ang = (k as f32) * std::f32::consts::FRAC_PI_2;
                    let rx = ir * ang.cos();
                    let ry = ir * ang.sin();
                    push_overlay_capsule(
                        gpu_bonds,
                        c + Vec3::new(rx, ry, -ihz),
                        c + Vec3::new(rx, ry, ihz),
                        inner_r,
                        inner_col,
                        0.62,
                    );
                }
            }
            eutactic_cad::ShapeFillKind::Sphere if h.x.max(h.y).max(h.z) > w + 1.0 => {
                let ir = h.x.max(h.y).max(h.z) - w;
                for (ring_axis, ring_ref) in
                    [(Vec3::Z, Vec3::X), (Vec3::Y, Vec3::X), (Vec3::X, Vec3::Y)]
                {
                    push_gizmo_ring(
                        gizmo_arcs, c, ring_axis, ring_ref, ir, inner_r, inner_col, 0.66,
                    );
                }
            }
            _ => {}
        }
    }

    // Machined analytical collar rings around all 7 ray-pickable handles, plus an outward solid
    // machined cone indicator on the actively hovered/dragged face handle.
    let handle_r = (max_h.max(3.0) * 0.085).clamp(0.48, 1.35);
    let collar_tube = (handle_r * 0.16).clamp(0.06, 0.18);
    let gold = [0.98, 0.84, 0.24, 1.0];
    for handle in ShapeFillHandle::ALL {
        let pos = handle.world_pos(sf);
        let is_active = sf.active_handle == Some(handle);
        let h_col = if is_active {
            gold
        } else {
            match handle {
                ShapeFillHandle::Center => [0.22, 0.86, 0.94, 1.0],
                ShapeFillHandle::PosX | ShapeFillHandle::NegX => [0.95, 0.38, 0.34, 1.0],
                ShapeFillHandle::PosY | ShapeFillHandle::NegY => [0.28, 0.88, 0.52, 1.0],
                ShapeFillHandle::PosZ | ShapeFillHandle::NegZ => [0.34, 0.66, 0.98, 1.0],
            }
        };
        let collar_r = if is_active {
            handle_r * 1.62
        } else {
            handle_r * 1.40
        };
        if let Some(outward) = handle.outward_dir() {
            let ref_v = if outward.z.abs() < 0.9 {
                Vec3::Z
            } else {
                Vec3::X
            };
            let u = outward.cross(ref_v).normalize_or(Vec3::Y);
            push_gizmo_ring(
                gizmo_arcs,
                pos,
                outward,
                u,
                collar_r,
                collar_tube,
                h_col,
                if is_active { 1.0 } else { 0.90 },
            );
            if is_active {
                let cone_base = pos + outward * (handle_r * 1.15);
                let cone_tip = pos + outward * (handle_r * 2.95);
                let cone_r = (handle_r * 0.62).clamp(0.28, 0.82);
                push_cone_arrowhead(gpu_bonds, cone_base, cone_tip, cone_r, gold, 1.0);
            }
        } else {
            push_gizmo_ring(
                gizmo_arcs,
                pos,
                Vec3::Z,
                Vec3::X,
                collar_r,
                collar_tube,
                h_col,
                if is_active { 1.0 } else { 0.92 },
            );
            if is_active {
                push_gizmo_ring(
                    gizmo_arcs,
                    pos,
                    Vec3::X,
                    Vec3::Y,
                    collar_r,
                    collar_tube,
                    gold,
                    1.0,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_factory_workpiece_gpu_atoms(
    workpiece: &Assembly,
    workpiece_part_id: u16,
    workpiece_z_offset: f64,
    highlight_sids: &[u32],
    settings: ViewportSettings,
    cached_positions: &mut Vec<Vec3>,
    cached_radii: &mut Vec<f32>,
    cached_part_ids: &mut Vec<u16>,
    cached_cut_exempt: &mut Vec<bool>,
) -> Vec<GpuAtom> {
    let mut out = Vec::with_capacity(workpiece.atoms.len());
    for atom in &workpiece.atoms {
        let p3 = Vec3::new(
            atom.pos[0] as f32,
            atom.pos[1] as f32,
            (atom.pos[2] + workpiece_z_offset) as f32,
        );
        let is_vis = !(settings.hide_hydrogens && atom.element == Element::H);
        let radius = if is_vis {
            match settings.render_style {
                RenderStyle::SpaceFilling => atom.element.vdw_radius_angstrom() as f32,
                RenderStyle::BallAndStick => atom.element.display_radius_angstrom(),
                RenderStyle::CovalentLattice => 0.21,
            }
        } else {
            0.0
        };
        cached_positions.push(p3);
        cached_radii.push(radius);
        cached_part_ids.push(workpiece_part_id);
        cached_cut_exempt.push(true);

        let is_highlighted = highlight_sids.contains(&atom.stable_id);
        let rgb = if is_highlighted && settings.overlay_reactive_events {
            [0.18, 0.94, 0.68]
        } else if is_highlighted {
            [0.20, 0.90, 0.80]
        } else {
            match settings.lens {
                ViewportLens::Subassembly => part_palette(workpiece_part_id),
                _ => atom.element.cpk_rgb(),
            }
        };
        let state = if is_highlighted {
            if settings.overlay_reactive_events {
                7
            } else {
                1
            }
        } else {
            0
        };
        let ao = if is_highlighted {
            1.0
        } else if atom.element == Element::H {
            0.96
        } else {
            0.88
        };
        out.push(GpuAtom {
            pos_radius: [p3.x, p3.y, p3.z, radius],
            color_ao: [rgb[0], rgb[1], rgb[2], ao],
            flags: [state, 1, 0, u32::from(workpiece_part_id)],
        });
    }
    out
}

/// Fast `3.2 Å`-radius bulk-interior seal check used when Live GPU Neural Cavity AO is active
/// (avoids the `5.6 Å` CPU AO neighbor loop on edits while preserving exact `Space-Filling`
/// interior atom culling).
fn compute_bulk_interior_only(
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
fn compute_baked_cavity_ao_and_interior(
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

fn clearance_color(dist_angstrom: f32) -> [f32; 3] {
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
fn surface_charge_color(q_e: f32) -> [f32; 3] {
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
fn heat_ramp(t: f32) -> [f32; 3] {
    crate::theme::LatticeViewportPalette::heat_ramp(t)
}

fn create_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("eutactic-color-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("eutactic-depth-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let cv = color.create_view(&wgpu::TextureViewDescriptor::default());
    let dv = depth.create_view(&wgpu::TextureViewDescriptor::default());
    (color, cv, dv)
}

fn create_storage_buf(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
    stride: usize,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (capacity.max(1) * stride) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    atom_buf: &wgpu::Buffer,
    bond_buf: &wgpu::Buffer,
    part_transform_buf: &wgpu::Buffer,
    gizmo_arc_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("eutactic-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: atom_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bond_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: part_transform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: gizmo_arc_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_shadow_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    cavity_ao: &crate::cavity_ao::CavityAoGpu,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("eutactic-shadow-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cavity_ao.atom_ao_buf().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(cavity_ao.volume_view()),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(cavity_ao.volume_sampler()),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cavity_ao.render_uniform_buf().as_entire_binding(),
            },
        ],
    })
}

/// Computes cutaway uniform clip bounds so unsliced axes (`>= 0.999`) stay completely
/// unbounded (`±1e6 Å`) and live-animated parts (e.g. Stewart hexapod `+Z` upstrokes)
/// never clip against their rest-pose AABB.
fn compute_cutaway_clip_bounds(
    scene_bounds: Option<Aabb>,
    settings: ViewportSettings,
    near_plane: f32,
) -> ([f32; 4], [f32; 4]) {
    let sx = settings.slice_x < 0.999;
    let sy = settings.slice_y < 0.999;
    let sz = settings.slice_z < 0.999;
    let cutaway_active = sx || sy || sz;
    if !cutaway_active {
        return (
            [-1.0e6, -1.0e6, -1.0e6, 0.0],
            [1.0e6, 1.0e6, 1.0e6, near_plane],
        );
    }
    match scene_bounds {
        Some(bb) => {
            let min = Vec3::new(
                bb.min.x as f32 - 2.0,
                bb.min.y as f32 - 2.0,
                bb.min.z as f32 - 2.0,
            );
            let max_full = Vec3::new(
                bb.max.x as f32 + 2.0,
                bb.max.y as f32 + 2.0,
                bb.max.z as f32 + 2.0,
            );
            let span = max_full - min;
            let cmax_x = if sx {
                min.x + span.x * settings.slice_x.clamp(0.05, 1.0)
            } else {
                1.0e6
            };
            let cmax_y = if sy {
                min.y + span.y * settings.slice_y.clamp(0.05, 1.0)
            } else {
                1.0e6
            };
            let cmax_z = if sz {
                min.z + span.z * settings.slice_z.clamp(0.05, 1.0)
            } else {
                1.0e6
            };
            (
                [-1.0e6, -1.0e6, -1.0e6, 1.0],
                [cmax_x, cmax_y, cmax_z, near_plane],
            )
        }
        None => (
            [-1.0e6, -1.0e6, -1.0e6, 0.0],
            [1.0e6, 1.0e6, 1.0e6, near_plane],
        ),
    }
}

/// Encodes an RGBA8 pixel buffer into a spec-compliant, DEFLATE-compressed PNG image
/// (pure Rust via `flate2`, `unsafe_code = "forbid"`).
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let zlib = encode_rgba_zlib_compressed(width, height, rgba)?;

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8-bit depth
    ihdr[9] = 6; // RGBA color type
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn encode_rgba_zlib_compressed(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Write;

    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "Image dimensions overflow.".to_string())?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(format!(
            "Invalid RGBA buffer length {} for {}x{} frame.",
            rgba.len(),
            width,
            height
        ));
    }
    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        let start = y * row_bytes;
        let row = &rgba[start..start + row_bytes];
        // Filter type 1 (Sub) compresses smooth molecular shading 10-30x better than stored blocks.
        raw.push(1u8);
        for (x, &b) in row.iter().enumerate() {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&raw)
        .map_err(|e| format!("PNG zlib compression failed: {e}"))?;
    enc.finish()
        .map_err(|e| format!("PNG zlib finish failed: {e}"))
}

/// Encodes a sequence of equal-sized RGBA8 frames into a lossless, DEFLATE-compressed,
/// browser- and macOS-native **Animated PNG (APNG)** (`IHDR` + `acTL` + `fcTL` + `IDAT`/`fdAT` +
/// `IEND`, `unsafe_code = "forbid"`).
pub fn encode_rgba8_apng(
    width: u32,
    height: u32,
    frames_rgba: &[Vec<u8>],
    fps: u16,
) -> Result<Vec<u8>, String> {
    if frames_rgba.is_empty() {
        return Err("Cannot encode APNG with zero frames.".to_string());
    }
    if frames_rgba.len() == 1 {
        return encode_rgba8_png(width, height, &frames_rgba[0]);
    }
    let num_frames = u32::try_from(frames_rgba.len()).unwrap_or(u32::MAX);
    let delay_num: u16 = 1;
    let delay_den: u16 = fps.clamp(1, 60);

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    write_png_chunk(&mut out, *b"IHDR", &ihdr);

    // acTL: num_frames, num_plays (0 = infinite loop)
    let mut actl = [0u8; 8];
    actl[0..4].copy_from_slice(&num_frames.to_be_bytes());
    actl[4..8].copy_from_slice(&0u32.to_be_bytes());
    write_png_chunk(&mut out, *b"acTL", &actl);

    let mut seq_num: u32 = 0;
    for (idx, frame) in frames_rgba.iter().enumerate() {
        let zlib = encode_rgba_zlib_compressed(width, height, frame)?;
        let mut fctl = [0u8; 26];
        fctl[0..4].copy_from_slice(&seq_num.to_be_bytes());
        seq_num = seq_num.wrapping_add(1);
        fctl[4..8].copy_from_slice(&width.to_be_bytes());
        fctl[8..12].copy_from_slice(&height.to_be_bytes());
        // x_offset = 0, y_offset = 0
        fctl[20..22].copy_from_slice(&delay_num.to_be_bytes());
        fctl[22..24].copy_from_slice(&delay_den.to_be_bytes());
        fctl[24] = 0; // APNG_DISPOSE_OP_NONE
        fctl[25] = 0; // APNG_BLEND_OP_SOURCE
        write_png_chunk(&mut out, *b"fcTL", &fctl);

        if idx == 0 {
            write_png_chunk(&mut out, *b"IDAT", &zlib);
        } else {
            let mut fdat = Vec::with_capacity(4 + zlib.len());
            fdat.extend_from_slice(&seq_num.to_be_bytes());
            seq_num = seq_num.wrapping_add(1);
            fdat.extend_from_slice(&zlib);
            write_png_chunk(&mut out, *b"fdAT", &fdat);
        }
    }

    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, &chunk_type);
    crc = crc32_update(crc, data) ^ 0xFFFF_FFFF;
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_impostor_shader_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(IMPOSTOR_WGSL)
            .expect("impostors.wgsl failed WGSL parsing");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("impostors.wgsl failed naga validation");
    }

    #[test]
    fn space_filling_freehand_reticle_hugs_curved_vdw_surface_without_sinking() {
        let anchor_center = Vec3::new(1.0, 2.0, 3.0);
        let outward = Vec3::new(1.0, 1.0, 1.0).normalize();
        let h_vdw = Element::H.vdw_radius_angstrom() as f32;
        let ghost = FreehandGhostOverlay {
            ghost_atoms: vec![(anchor_center + outward * 0.45, Element::C, true)],
            ghost_bonds: vec![(
                anchor_center - outward * 1.09,
                anchor_center + outward * 0.45,
                true,
            )],
            hovered_anchor: Some(FreehandAtomAnchor {
                center: anchor_center,
                element: Element::H,
                outward_dir: outward,
            }),
            erase_target: Some(FreehandAtomAnchor {
                center: anchor_center,
                element: Element::H,
                outward_dir: outward,
            }),
        };
        let mut bonds = Vec::new();
        let mut arcs = Vec::new();
        append_freehand_ghost_overlays(&mut bonds, &mut arcs, &ghost, RenderStyle::SpaceFilling);
        assert_eq!(
            arcs.len(),
            3,
            "expected 1 Draw crown ring + 2 Erase dome rings"
        );
        assert!(
            bonds.iter().all(|b| b.part_ids[3] == BOND_SHAPE_CAPSULE),
            "every freehand ghost strut must be an analytical capsule"
        );
        for arc in &arcs {
            let c = Vec3::new(
                arc.center_major_r[0],
                arc.center_major_r[1],
                arc.center_major_r[2],
            );
            let major_r = arc.center_major_r[3];
            let minor_r = arc.axis_minor_r[3];
            let axial_offset = (c - anchor_center).length();
            // Every point on the torus centerline has exact radial distance sqrt(h^2 + R^2) from
            // `anchor_center`; it must hug the curved vdW surface cleanly without sinking inside.
            let surf_dist = axial_offset.hypot(major_r);
            assert!(
                surf_dist >= h_vdw + minor_r * 0.80 && surf_dist <= h_vdw + minor_r * 1.25,
                "ring radial distance {surf_dist:.4} Å did not hug H vdW surface {h_vdw:.2} Å (tube {minor_r:.4} Å)"
            );
        }
    }

    #[test]
    fn analytical_gizmos_emit_zero_flat_bond_quads() {
        let mut bonds = Vec::new();
        let mut arcs = Vec::new();
        let drives = [
            JointDriveOverlay {
                origin: Vec3::ZERO,
                dir: Vec3::Z,
                radius: 16.0,
                kind: DriveOverlayKind::RotaryMotor,
                direction_sign: 1.0,
                intensity: 0.6,
            },
            JointDriveOverlay {
                origin: Vec3::new(10.0, 0.0, 0.0),
                dir: Vec3::X,
                radius: 12.0,
                kind: DriveOverlayKind::LinearActuator,
                direction_sign: -1.0,
                intensity: 0.4,
            },
            JointDriveOverlay {
                origin: Vec3::new(0.0, 10.0, 0.0),
                dir: Vec3::Z,
                radius: 15.0,
                kind: DriveOverlayKind::AnchorPin,
                direction_sign: 1.0,
                intensity: 0.0,
            },
            JointDriveOverlay {
                origin: Vec3::new(0.0, -10.0, 0.0),
                dir: Vec3::Z,
                radius: 15.0,
                kind: DriveOverlayKind::CarbonLockAnchor,
                direction_sign: 1.0,
                intensity: 0.0,
            },
        ];
        append_joint_drive_overlays(&mut bonds, &mut arcs, &drives);
        append_transform_gizmo_overlays(
            &mut bonds,
            &mut arcs,
            TransformGizmoOverlay {
                origin: Vec3::ZERO,
                scale: 20.0,
                mode: TransformGizmoMode::Rotate,
                active_axis: Some(TransformGizmoAxis::Z),
            },
        );
        // Zero flat ribbon quads (`part_ids[3] == 0`); every gizmo primitive is an analytical
        // cone (`1`), analytical capsule (`2`), or analytical torus arc (`GpuGizmoArc`).
        assert!(
            bonds
                .iter()
                .all(|b| b.part_ids[3] == BOND_SHAPE_CONE || b.part_ids[3] == BOND_SHAPE_CAPSULE),
            "expected every gizmo bond to use analytical cone or capsule impostors"
        );
        assert_eq!(
            arcs.len(),
            2 + 2 + 2 + 3,
            "2 rotary arcs + 2 anchor rings + 2 carbon-lock rings + 3 rotate gizmo rings"
        );
    }

    #[test]
    fn bulk_interior_culling_identifies_buried_diamond_core_without_culling_surface() {
        let built = eutactic_cad::build_preset(
            &eutactic_cad::PresetParams::default_for(eutactic_cad::PresetKind::HeteroatomicBearing),
            &eutactic_core::BuildBudget::default(),
        )
        .expect("default heteroatomic bearing");
        let positions = built.assembly.posed_positions();
        let visible_parts = vec![true; built.assembly.parts.len().max(1)];
        let (_ao, interior) = compute_baked_cavity_ao_and_interior(
            &built.assembly,
            &positions,
            &visible_parts,
            false,
        );
        let n_interior = interior.iter().filter(|&&b| b).count();
        let n_total = built.assembly.atoms.len();
        assert!(
            n_interior > n_total / 4 && n_interior < n_total,
            "expected substantial bulk interior culling on strained-shell bearing housing, got {n_interior}/{n_total}"
        );
        for (atom, &is_int) in built.assembly.atoms.iter().zip(interior.iter()) {
            if atom.element == Element::H || atom.element == Element::F {
                assert!(
                    !is_int,
                    "surface passivant atom must never be interior-culled"
                );
            }
        }
    }

    #[test]
    fn cutaway_clip_bounds_never_clip_animated_parts_on_unsliced_axes() {
        let bb = Aabb {
            min: glam::DVec3::new(-40.0, -40.0, -5.0),
            max: glam::DVec3::new(40.0, 40.0, 62.0),
        };
        let rest = ViewportSettings::default();
        let (cmin, cmax) = compute_cutaway_clip_bounds(Some(bb), rest, 0.5);
        assert_eq!(
            cmin[3], 0.0,
            "cutaway_active must be 0 when all slices are 100%"
        );
        assert!(
            cmax[2] > 1.0e5 && cmin[2] < -1.0e5,
            "Z must stay unbounded when unsliced so +Z upstrokes never clip"
        );

        let x_sliced = ViewportSettings {
            slice_x: 0.52,
            ..ViewportSettings::default()
        };
        let (smin, smax) = compute_cutaway_clip_bounds(Some(bb), x_sliced, 0.5);
        assert_eq!(smin[3], 1.0, "cutaway_active must be 1 when X is sliced");
        assert!(
            smax[0] > -10.0 && smax[0] < 10.0,
            "sliced X axis should clip near midpoint, got {}",
            smax[0]
        );
        assert!(
            smax[1] > 1.0e5 && smax[2] > 1.0e5,
            "unsliced Y and Z axes must stay unbounded even when X is sliced"
        );
    }

    #[test]
    fn png_encoder_produces_valid_spec_compliant_header_and_chunks() {
        let rgba = [
            255u8, 0, 0, 255, 0, 255, 0, 255, // row 0
            0, 0, 255, 255, 255, 255, 255, 255, // row 1
        ];
        let png = encode_rgba8_png(2, 2, &rgba).expect("encode 2x2 png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes([png[16], png[17], png[18], png[19]]), 2);
        assert_eq!(u32::from_be_bytes([png[20], png[21], png[22], png[23]]), 2);
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(png.ends_with(b"IEND\xae\x42\x60\x82"));
    }

    #[test]
    fn apng_encoder_produces_valid_multiframe_stream() {
        let f0 = vec![
            255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let f1 = vec![
            0u8, 255, 0, 255, 0, 0, 255, 255, 255, 0, 0, 255, 128, 128, 128, 255,
        ];
        let apng = encode_rgba8_apng(2, 2, &[f0, f1], 24).expect("encode 2-frame apng");
        assert!(apng.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(apng.windows(4).any(|w| w == b"acTL"));
        assert!(apng.windows(4).any(|w| w == b"fcTL"));
        assert!(apng.windows(4).any(|w| w == b"IDAT"));
        assert!(apng.windows(4).any(|w| w == b"fdAT"));
        assert!(apng.ends_with(b"IEND\xae\x42\x60\x82"));
    }
}

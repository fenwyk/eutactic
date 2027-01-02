//! 3D viewport overlay descriptors and analytical ray-impostor geometry builders
//! (joint drive arrows, approach cones, transform gizmos, freehand ghosts, and shape-fill handles).

use eutactic_core::Element;
use glam::{Quat, Vec3};

use super::ao_cpu::rendered_atom_radius;
use super::{
    BOND_SHAPE_CAPSULE, BOND_SHAPE_CONE, GpuBond, GpuGizmoArc, RenderStyle, WORLD_OVERLAY_PART,
};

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
    /// Rotation ring around the shape's local `X` axis (red).
    RotateX,
    /// Rotation ring around the shape's local `Y` axis (green).
    RotateY,
    /// Rotation ring around the shape's local `Z` axis (blue).
    RotateZ,
}

impl ShapeFillHandle {
    /// All 7 sphere-bead position/size handles in hit-test order.
    pub const FACE_HANDLES: [Self; 7] = [
        Self::Center,
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// The 3 orthogonal analytical rotation ring handles (`X`, `Y`, `Z`).
    pub const ROTATE_HANDLES: [Self; 3] = [Self::RotateX, Self::RotateY, Self::RotateZ];

    /// All 10 interactive shape handles (face/center beads + rotation rings).
    pub const ALL: [Self; 10] = [
        Self::Center,
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
        Self::RotateX,
        Self::RotateY,
        Self::RotateZ,
    ];

    /// Returns `true` when this handle is one of the 3 rotation rings.
    #[must_use]
    pub const fn is_rotation_ring(self) -> bool {
        matches!(self, Self::RotateX | Self::RotateY | Self::RotateZ)
    }

    /// Local-space rotation axis for ring handles (`None` for face/center handles).
    #[must_use]
    pub const fn rotation_axis_local(self) -> Option<Vec3> {
        match self {
            Self::RotateX => Some(Vec3::X),
            Self::RotateY => Some(Vec3::Y),
            Self::RotateZ => Some(Vec3::Z),
            _ => None,
        }
    }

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
        let local = match self {
            Self::Center | Self::RotateX | Self::RotateY | Self::RotateZ => Vec3::ZERO,
            Self::PosX => Vec3::new(rx, 0.0, 0.0),
            Self::NegX => Vec3::new(-rx, 0.0, 0.0),
            Self::PosY => Vec3::new(0.0, ry, 0.0),
            Self::NegY => Vec3::new(0.0, -ry, 0.0),
            Self::PosZ => Vec3::new(0.0, 0.0, rz),
            Self::NegZ => Vec3::new(0.0, 0.0, -rz),
        };
        c + overlay.rotation * local
    }

    /// Local-space outward axis unit vector for face handles (`None` for center / rotation rings).
    #[must_use]
    pub const fn outward_dir(self) -> Option<Vec3> {
        match self {
            Self::Center | Self::RotateX | Self::RotateY | Self::RotateZ => None,
            Self::PosX => Some(Vec3::X),
            Self::NegX => Some(Vec3::NEG_X),
            Self::PosY => Some(Vec3::Y),
            Self::NegY => Some(Vec3::NEG_Y),
            Self::PosZ => Some(Vec3::Z),
            Self::NegZ => Some(Vec3::NEG_Z),
        }
    }

    /// World-space outward axis unit vector for face handles, rotated by `overlay.rotation`.
    #[must_use]
    pub fn world_outward_dir(self, overlay: &ShapeFillOverlay) -> Option<Vec3> {
        self.outward_dir()
            .map(|d| (overlay.rotation * d).normalize_or(d))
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
            Self::RotateX => "Rotate X",
            Self::RotateY => "Rotate Y",
            Self::RotateZ => "Rotate Z",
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
    /// World-space orientation quaternion around `center`.
    pub rotation: Quat,
    /// Wall thickness (`Å`) rendered as an inner analytical cavity wireframe in `HollowShell` mode.
    pub wall_thickness_a: f32,
    /// Currently hovered or actively dragged handle.
    pub active_handle: Option<ShapeFillHandle>,
}

impl ShapeFillOverlay {
    /// Radius (`Å`) of the 3 outer analytical RGB rotation rings framing the shape cage.
    #[must_use]
    pub fn rotation_ring_radius(&self) -> f32 {
        let h = Vec3::new(
            self.half_extents.x.abs().max(1.5),
            self.half_extents.y.abs().max(1.5),
            self.half_extents.z.abs().max(1.5),
        );
        let base_r = match self.kind {
            eutactic_cad::ShapeFillKind::Box => h.length(),
            eutactic_cad::ShapeFillKind::Cylinder => h.x.max(h.y).hypot(h.z),
            eutactic_cad::ShapeFillKind::Sphere => h.x.max(h.y).max(h.z),
        };
        base_r * 1.16 + 0.9
    }
}

/// Appends a solid analytical ray-traced 3D machined cone arrowhead (`part_ids.w = 1`) from
/// circular base center `base` (radius `base_radius`) to sharp apex `tip`.
pub(super) fn push_cone_arrowhead(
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

pub(super) fn push_overlay_capsule(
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
pub(super) fn push_gizmo_arc(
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
pub(super) fn push_gizmo_ring(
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
pub(super) fn append_joint_drive_overlays(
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
pub(super) fn append_approach_cone_overlays(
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
pub(super) fn append_transform_gizmo_overlays(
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

/// Appends exact analytical 3D capsule struts and machined torus-arc snap halo rings for the
/// live Freehand Atom & Bond Draw ghost preview (`WORLD_OVERLAY_PART`).
///
/// In [`RenderStyle::SpaceFilling`], target reticles are placed on a constant-radius spherical
/// latitude ring (`R_surf = R_vdw + 0.90 * tube_r`) hugging the exposed curved dome of the hovered
/// atom so they never sink into large vdW spheres or get buried by neighboring atoms.
pub(super) fn append_freehand_ghost_overlays(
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
pub(super) fn append_shape_fill_overlays(
    gpu_bonds: &mut Vec<GpuBond>,
    gizmo_arcs: &mut Vec<GpuGizmoArc>,
    sf: &ShapeFillOverlay,
) {
    let c = sf.center;
    let rot = sf.rotation;
    let ax_x = (rot * Vec3::X).normalize_or(Vec3::X);
    let ax_y = (rot * Vec3::Y).normalize_or(Vec3::Y);
    let ax_z = (rot * Vec3::Z).normalize_or(Vec3::Z);
    let to_world = |local: Vec3| c + rot * local;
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
                to_world(Vec3::new(-h.x, -h.y, -h.z)),
                to_world(Vec3::new(h.x, -h.y, -h.z)),
                to_world(Vec3::new(h.x, h.y, -h.z)),
                to_world(Vec3::new(-h.x, h.y, -h.z)),
                to_world(Vec3::new(-h.x, -h.y, h.z)),
                to_world(Vec3::new(h.x, -h.y, h.z)),
                to_world(Vec3::new(h.x, h.y, h.z)),
                to_world(Vec3::new(-h.x, h.y, h.z)),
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
                    to_world(Vec3::new(0.0, 0.0, z_off)),
                    ax_z,
                    ax_x,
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
                    to_world(Vec3::new(rx, ry, -h.z)),
                    to_world(Vec3::new(rx, ry, h.z)),
                    wire_r,
                    col,
                    0.94,
                );
            }
        }
        eutactic_cad::ShapeFillKind::Sphere => {
            let r = h.x.max(h.y).max(h.z);
            // 3 exact orthogonal analytical great-circle torus rings (3 GPU instances total).
            for (ring_axis, ring_ref) in [(ax_z, ax_x), (ax_y, ax_x), (ax_x, ax_y)] {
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
                    to_world(Vec3::new(-ih.x, -ih.y, -ih.z)),
                    to_world(Vec3::new(ih.x, -ih.y, -ih.z)),
                    to_world(Vec3::new(ih.x, ih.y, -ih.z)),
                    to_world(Vec3::new(-ih.x, ih.y, -ih.z)),
                    to_world(Vec3::new(-ih.x, -ih.y, ih.z)),
                    to_world(Vec3::new(ih.x, -ih.y, ih.z)),
                    to_world(Vec3::new(ih.x, ih.y, ih.z)),
                    to_world(Vec3::new(-ih.x, ih.y, ih.z)),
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
                        to_world(Vec3::new(0.0, 0.0, z_off)),
                        ax_z,
                        ax_x,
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
                        to_world(Vec3::new(rx, ry, -ihz)),
                        to_world(Vec3::new(rx, ry, ihz)),
                        inner_r,
                        inner_col,
                        0.62,
                    );
                }
            }
            eutactic_cad::ShapeFillKind::Sphere if h.x.max(h.y).max(h.z) > w + 1.0 => {
                let ir = h.x.max(h.y).max(h.z) - w;
                for (ring_axis, ring_ref) in [(ax_z, ax_x), (ax_y, ax_x), (ax_x, ax_y)] {
                    push_gizmo_ring(
                        gizmo_arcs, c, ring_axis, ring_ref, ir, inner_r, inner_col, 0.66,
                    );
                }
            }
            _ => {}
        }
    }

    let gold = [0.98, 0.84, 0.24, 1.0];

    // 3 outer orthogonal analytical RGB rotation rings (`Rotate X / Y / Z`) framing the cage so
    // any Box, Cylinder, or Sphere can be tilted to any 3D orientation directly in the viewport.
    let rot_ring_r = sf.rotation_ring_radius();
    let rot_tube_base = (wire_r * 0.92).clamp(0.09, 0.26);
    for (handle, axis_dir, ref_dir, base_col) in [
        (
            ShapeFillHandle::RotateX,
            ax_x,
            ax_y,
            [0.95, 0.34, 0.30, 1.0],
        ),
        (
            ShapeFillHandle::RotateY,
            ax_y,
            ax_z,
            [0.26, 0.88, 0.48, 1.0],
        ),
        (
            ShapeFillHandle::RotateZ,
            ax_z,
            ax_x,
            [0.30, 0.62, 0.98, 1.0],
        ),
    ] {
        let is_active = sf.active_handle == Some(handle);
        push_gizmo_ring(
            gizmo_arcs,
            c,
            axis_dir,
            ref_dir,
            rot_ring_r,
            if is_active {
                rot_tube_base * 1.48
            } else {
                rot_tube_base
            },
            if is_active { gold } else { base_col },
            if is_active { 1.0 } else { 0.78 },
        );
    }

    // Machined analytical collar rings around all 7 ray-pickable face/center handles, plus an
    // outward solid machined cone indicator on the actively hovered/dragged face handle.
    let handle_r = (max_h.max(3.0) * 0.085).clamp(0.48, 1.35);
    let collar_tube = (handle_r * 0.16).clamp(0.06, 0.18);
    for handle in ShapeFillHandle::FACE_HANDLES {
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
                ShapeFillHandle::RotateX | ShapeFillHandle::RotateY | ShapeFillHandle::RotateZ => {
                    gold
                }
            }
        };
        let collar_r = if is_active {
            handle_r * 1.62
        } else {
            handle_r * 1.40
        };
        if let Some(outward) = handle.world_outward_dir(sf) {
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
                ax_z,
                ax_x,
                collar_r,
                collar_tube,
                h_col,
                if is_active { 1.0 } else { 0.92 },
            );
            if is_active {
                push_gizmo_ring(
                    gizmo_arcs,
                    pos,
                    ax_x,
                    ax_y,
                    collar_r,
                    collar_tube,
                    gold,
                    1.0,
                );
            }
        }
    }
}

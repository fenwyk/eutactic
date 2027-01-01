//! Zero-copy shared-device `wgpu 31` analytical ray-impostor renderer for `eutactic-app`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eutactic_core::{Aabb, DfmReport, DrcReport, DynamicBond, SubboxRole};
use glam::Vec3;

use crate::camera::OrbitCamera;

mod ao_cpu;
mod capture;
mod overlays;
mod picking;
mod png_codec;
mod upload;

pub use overlays::{
    ApproachConeOverlay, ChemistryZoneOverlay, ClosestPairOverlay, DriveOverlayKind,
    FreehandAtomAnchor, FreehandGhostOverlay, JointDriveOverlay, ShapeFillHandle, ShapeFillOverlay,
    TransformGizmoAxis, TransformGizmoMode, TransformGizmoOverlay,
};
pub use png_codec::{encode_rgba8_apng, encode_rgba8_png};

const IMPOSTOR_WGSL: &str = include_str!("../impostors.wgsl");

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

/// Borrowed per-atom diagnostics uploaded alongside an [`eutactic_core::Assembly`] for active lens coloring.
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
    /// Multi-atom batch / query selection highlighted in 3D with Optical Teal selection halos.
    pub selected_atoms: &'a [usize],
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
    /// Active chemical element color palette for CPK atom rendering (impostors + path tracer).
    pub element_palette: eutactic_core::ElementPalette,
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
    /// Active theme sRGB `[success, warning, error]` colors for 3D diagnostic lenses
    /// (`AtomicDrc`, `AtomicDfm`, `ClearanceMap`, `SubboxCoupling`), matching the Lens Legend HUD.
    pub semantic_colors: [[f32; 3]; 3],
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
    /// When `true` and [`ViewportLens::AtomicDfm`] is active with advisory chemical risk scores,
    /// colors exposed sites by advisory chemical risk (`green -> amber -> red`) instead of pure
    /// geometric 5-axis cone status (`Clear / Tight / Blocked`).
    pub dfm_chemical_heatmap: bool,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            lens: ViewportLens::ElementCpk,
            element_palette: eutactic_core::ElementPalette::default(),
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
            semantic_colors: [
                [0.247, 0.816, 0.545],
                [0.918, 0.702, 0.282],
                [0.949, 0.427, 0.427],
            ],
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
            dfm_chemical_heatmap: true,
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
            | ((settings.cavity_ao.index() as u32) << 6)
            | ((settings.element_palette.index() as u32) << 8);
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

#[cfg(test)]
mod tests {
    use super::ao_cpu::{
        SPHERE_COVER_DIRS_64, compute_baked_cavity_ao_and_interior, compute_bulk_interior_only,
    };
    use super::overlays::*;
    use super::*;
    use eutactic_core::Element;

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
        let fast_interior =
            compute_bulk_interior_only(&built.assembly, &positions, &visible_parts, false);
        assert_eq!(
            interior, fast_interior,
            "Classic CPU AO and Neural/Off fast bulk-interior paths must agree bit-for-bit"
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
    fn bulk_interior_never_culls_curved_inner_bore_atoms_at_any_rotation() {
        use eutactic_core::{Assembly, Atom, Hybridization, PartMeta};

        // Reproduce the barrel-tapered 34-fold inner-bore oxygen shell from Drexler's large
        // molecular bearing (`r = 11.52 Å` at `z = ±1.23 Å`, `r = 11.48 Å` at `z = ±3.63 Å`),
        // where axial `O` neighbors sit `0.04 Å` radially inward and previously fooled the
        // world-axis Cartesian octant check on diagonal azimuth arcs.
        let mut asm = Assembly::new("Curved Bore");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Inner Shaft".to_string(),
            material_summary: "C/O".to_string(),
            visible: true,
            frozen: false,
        });
        let mut uid = 1u32;
        let n_ring = 34usize;
        let o_layers = [
            (-6.00_f64, 11.29_f64),
            (-3.63, 11.48),
            (-1.23, 11.52),
            (1.23, 11.52),
            (3.63, 11.48),
            (6.00, 11.29),
        ];
        for &(z, r) in &o_layers {
            for k in 0..n_ring {
                let th = std::f64::consts::TAU * (k as f64) / (n_ring as f64);
                asm.atoms.push(Atom::new(
                    [r * th.cos(), r * th.sin(), z],
                    Element::O,
                    Hybridization::Sp3,
                    0,
                    uid,
                ));
                uid += 1;
            }
        }
        // Back the oxygen bore wall with dense carbon backing rings (`r = 12.3..14.0 Å`) just like
        // the real bearing shaft so every `O` has `>= 4` close heavy neighbors within `2.25 Å`.
        let c_layers = [
            (-4.89_f64, 12.21_f64, 0.0_f64),
            (-2.46, 12.33, 0.0),
            (0.00, 12.31, 0.0),
            (2.46, 12.33, 0.0),
            (4.89, 12.21, 0.0),
            (-2.51, 13.23, 0.5),
            (0.00, 13.17, 0.5),
            (2.51, 13.23, 0.5),
        ];
        for &(z, r, phase) in &c_layers {
            for k in 0..n_ring {
                let th = std::f64::consts::TAU * ((k as f64) + phase) / (n_ring as f64);
                asm.atoms.push(Atom::new(
                    [r * th.cos(), r * th.sin(), z],
                    Element::C,
                    Hybridization::Sp3,
                    0,
                    uid,
                ));
                uid += 1;
            }
        }

        let visible_parts = vec![true];
        let base_positions = asm.posed_positions();
        let rotations = [
            glam::DQuat::IDENTITY,
            glam::DQuat::from_rotation_z(0.65),
            glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.42, -0.71, 1.13),
            glam::DQuat::from_euler(glam::EulerRot::XYZ, -1.2, 0.88, -0.35),
        ];
        for rot in rotations {
            let rotated: Vec<glam::DVec3> = base_positions.iter().map(|&p| rot * p).collect();
            let (_ao, classic) =
                compute_baked_cavity_ao_and_interior(&asm, &rotated, &visible_parts, false);
            let fast = compute_bulk_interior_only(&asm, &rotated, &visible_parts, false);
            assert_eq!(
                classic, fast,
                "Classic and fast bulk-interior masks must match under rotation {rot:?}"
            );
            let culled_o = asm
                .atoms
                .iter()
                .zip(fast.iter())
                .filter(|(a, is_int)| a.element == Element::O && **is_int)
                .count();
            assert_eq!(
                culled_o, 0,
                "inner-bore oxygen atoms face an open cavity and must never be culled (rot={rot:?})"
            );
        }
    }

    #[test]
    fn bulk_interior_never_seals_atoms_using_neighbors_from_another_part() {
        use eutactic_core::{Assembly, Atom, Hybridization, PartMeta};

        let mut asm = Assembly::new("Two-Part Contact");
        for (id, name) in [(0u16, "Rotor"), (1u16, "Housing")] {
            asm.parts.push(PartMeta {
                id,
                name: name.to_string(),
                material_summary: "C".to_string(),
                visible: true,
                frozen: id == 1,
            });
        }
        // Center atom on Part 0 completely surrounded by a tight shell of Part 1 atoms at 1.54 Å.
        asm.atoms.push(Atom::new(
            [0.0, 0.0, 0.0],
            Element::C,
            Hybridization::Sp3,
            0,
            1,
        ));
        for (uid, &[ux, uy, uz]) in (2u32..).zip(SPHERE_COVER_DIRS_64[..16].iter()) {
            asm.atoms.push(Atom::new(
                [ux * 1.54, uy * 1.54, uz * 1.54],
                Element::C,
                Hybridization::Sp3,
                1,
                uid,
            ));
        }

        let positions = asm.posed_positions();
        let visible_parts = vec![true, true];
        let (_ao, classic) =
            compute_baked_cavity_ao_and_interior(&asm, &positions, &visible_parts, false);
        let fast = compute_bulk_interior_only(&asm, &positions, &visible_parts, false);
        assert_eq!(classic, fast);
        assert!(
            !fast[0],
            "Part 0 atom must not be sealed by Part 1 neighbors (housing may slice or move)"
        );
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

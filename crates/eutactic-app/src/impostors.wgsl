// Analytical ray-sphere & ray-cylinder impostor shader for eutactic-app (wgpu 31 / WebGPU).
// Supports Space-Filling (vdW), Ball & Stick, and Covalent Lattice modes with baked per-atom
// cavity Ambient Occlusion, subtle Goodsell/ChimeraX silhouette contour, and selective per-part cutaways.

struct Uniforms {
    view: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    light_view: mat4x4<f32>,
    light_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // xyz = clip_min, w = cutaway_active (1.0 when any X/Y/Z slice < 1.0)
    clip_min: vec4<f32>,
    // xyz = clip_max, w = near_plane distance
    clip_max: vec4<f32>,
    // xyz = view-space normalized key light direction (pre-transformed on CPU)
    light_dir: vec4<f32>,
    // x = style (0=SpaceFilling, 1=BallAndStick, 2=CovalentLattice), y = is_dark,
    // z = cut_housing_only (1.0 = exempt mobile parts from cutaway), w = bond_radius
    params: vec4<f32>,
    // xyz = active theme selection highlight accent (sRGB 0..1),
    // w = highlighted part_id (-1.0 = none) for instant zero-rebuild 3D part/context-menu rim
    selection_accent: vec4<f32>,
    // x = studio_shadows (1.0 = PCF directional shadows + studio hemisphere fill),
    // y = shadow_depth_bias, z = shadow_texel_size (1/2048), w = studio_hemi_strength
    studio_params: vec4<f32>,
}

struct GpuAtom {
    // xyz = rest position (Å), w = display radius (Å)
    pos_radius: vec4<f32>,
    // xyz = base RGB color for active lens, w = baked cavity ambient occlusion [0.24..1.0]
    color_ao: vec4<f32>,
    // x = highlight state (0=normal, 1=selected, 2=drc_error, 3=drc_warn),
    // y = cut_exempt (0/1), z = bulk_interior (1 = hermetically enclosed in Space-Filling mode),
    // w = part_id index into `part_transforms`
    flags: vec4<u32>,
}

struct GpuBond {
    a_pos: vec4<f32>,    // xyz = start, w = radius
    b_pos: vec4<f32>,    // xyz = end, w = dim factor * AO
    color: vec4<f32>,    // rgb = tint, a = cut_exempt (1.0 if exempt from housing-only cutaway)
    part_ids: vec4<u32>, // x = part_a, y = part_b (0xFFFFFFFFu = world-space overlay), z = 0, w = shape (0=bond, 1=cone, 2=capsule)
}

struct GpuGizmoArc {
    // xyz = world center, w = major radius R (Å)
    center_major_r: vec4<f32>,
    // xyz = unit ring normal (axis), w = minor tube radius r (Å)
    axis_minor_r: vec4<f32>,
    // xyz = unit vector in ring plane pointing to arc midpoint, w = half_angle in radians (PI = full 360° torus)
    mid_dir_half_angle: vec4<f32>,
    // rgb = base color * brightness, a = 1.0
    color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> atoms: array<GpuAtom>;
@group(0) @binding(2) var<storage, read> bonds: array<GpuBond>;
@group(0) @binding(3) var<storage, read> part_transforms: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> gizmo_arcs: array<GpuGizmoArc>;

struct CavityAoRenderUniforms {
    // xyz = grid_origin (Å), w = isotropic voxel size h (Å)
    grid_origin_voxel: vec4<f32>,
    // x = 1 / (64 * h), y = mode (0=ClassicCpu, 1=Neural, 2=Off), z = ao_min, w = ao_max
    grid_inv_span_mode: vec4<f32>,
}

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var<storage, read> atom_ao_cubes: array<vec4<u32>>;
@group(1) @binding(3) var ao_volume: texture_3d<f32>;
@group(1) @binding(4) var ao_sampler: sampler;
@group(1) @binding(5) var<uniform> ao_u: CavityAoRenderUniforms;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * (1.0 / 12.92);
    let hi = pow((x + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_studio_shadow(world_pos: vec3<f32>, n_world: vec3<f32>) -> f32 {
    if (u.studio_params.x < 0.5) {
        return 1.0;
    }
    let biased = world_pos + n_world * 0.16;
    let ls = u.light_view_proj * vec4<f32>(biased, 1.0);
    let uv = vec2<f32>(ls.x * 0.5 + 0.5, 0.5 - ls.y * 0.5);
    let ref_d = ls.z - u.studio_params.y;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || ref_d <= 0.0 || ref_d >= 1.0) {
        return 1.0;
    }
    let tx = u.studio_params.z;
    var vis = 0.0;
    // 9-tap soft PCF kernel using uniform-control-flow-safe `textureSampleCompareLevel`.
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(-tx, -tx), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(0.0, -tx), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(tx, -tx), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(-tx, 0.0), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv, ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(tx, 0.0), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(-tx, tx), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(0.0, tx), ref_d);
    vis += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(tx, tx), ref_d);
    return vis * (1.0 / 9.0);
}

struct AtomVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) view_center: vec3<f32>,
    @location(2) radius: f32,
    @location(3) base_color: vec3<f32>,
    @location(4) ao: f32,
    @location(5) state: f32,
    @location(6) @interpolate(flat) part_hi: f32,
    @location(7) @interpolate(flat) ao_pos: vec3<f32>,
    @location(8) @interpolate(flat) ao_neg: vec3<f32>,
}

@vertex
fn vs_atom(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> AtomVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];
    let atom = atoms[iid];
    var world_pos = atom.pos_radius.xyz;
    if (atom.flags.w != 0xFFFFFFFFu) {
        let part_m = part_transforms[atom.flags.w];
        world_pos = (part_m * vec4<f32>(atom.pos_radius.xyz, 1.0)).xyz;
    }
    let r = atom.pos_radius.w;
    let exempt = (u.params.z > 0.5) && (atom.flags.y != 0u);
    let is_space_fill = u.params.x < 0.5;
    let cutaway_active = u.clip_min.w > 0.5;

    var out: AtomVsOut;
    let clipped = cutaway_active && !exempt && (
        world_pos.x < u.clip_min.x || world_pos.x > u.clip_max.x
        || world_pos.y < u.clip_min.y || world_pos.y > u.clip_max.y
        || world_pos.z < u.clip_min.z || world_pos.z > u.clip_max.z
    );
    // In Space-Filling mode, hermetically buried bulk interior atoms stay culled unless
    // highlighted or within a 4.0 Å shell behind an active cutaway plane.
    let interior_culled = is_space_fill
        && (atom.flags.x == 0u)
        && (atom.flags.z != 0u)
        && (exempt || !cutaway_active || (
            world_pos.x < u.clip_max.x - 4.0
            && world_pos.y < u.clip_max.y - 4.0
            && world_pos.z < u.clip_max.z - 4.0
        ));
    if (r <= 0.0 || clipped || interior_culled) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(0.0);
        out.view_center = vec3<f32>(0.0);
        out.radius = 0.0;
        out.base_color = vec3<f32>(0.0);
        out.ao = 1.0;
        out.state = 0.0;
        out.part_hi = 0.0;
        out.ao_pos = vec3<f32>(1.0);
        out.ao_neg = vec3<f32>(1.0);
        return out;
    }

    let view_c = (u.view * vec4<f32>(world_pos, 1.0)).xyz;
    let near_plane = max(u.clip_max.w, 0.05);
    if (view_c.z + r > -near_plane) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(0.0);
        out.view_center = vec3<f32>(0.0);
        out.radius = 0.0;
        out.base_color = vec3<f32>(0.0);
        out.ao = 1.0;
        out.state = 0.0;
        out.part_hi = 0.0;
        out.ao_pos = vec3<f32>(1.0);
        out.ao_neg = vec3<f32>(1.0);
        return out;
    }

    // Exact perspective tangent-cone billboard radius (eliminates ~22% wasted corner fragments
    // vs. a fixed 1.15x quad while guaranteeing zero grazing clip at any zoom distance).
    let dist = max(-view_c.z, r * 1.05);
    let sin_a = min(r / dist, 0.94);
    let quad_scale = 1.025 / sqrt(max(1.0 - sin_a * sin_a, 0.08));
    let quad_r = r * quad_scale;

    // Screen-space frustum cull off-screen spheres before rasterization.
    let clip_c = u.proj * vec4<f32>(view_c, 1.0);
    let pad_x = quad_r * abs(u.proj[0][0]);
    let pad_y = quad_r * abs(u.proj[1][1]);
    if (abs(clip_c.x) > clip_c.w + pad_x || abs(clip_c.y) > clip_c.w + pad_y) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(0.0);
        out.view_center = vec3<f32>(0.0);
        out.radius = 0.0;
        out.base_color = vec3<f32>(0.0);
        out.ao = 1.0;
        out.state = 0.0;
        out.part_hi = 0.0;
        out.ao_pos = vec3<f32>(1.0);
        out.ao_neg = vec3<f32>(1.0);
        return out;
    }

    let view_p = view_c + vec3<f32>(corner.x * quad_r, corner.y * quad_r, 0.0);
    out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
    out.local_uv = corner * quad_scale;
    out.view_center = view_c;
    out.radius = r;
    out.base_color = atom.color_ao.xyz;
    out.ao = atom.color_ao.w;
    out.state = f32(atom.flags.x);
    let hi_part = u.selection_accent.w;
    let is_part_hi = (hi_part >= 0.0)
        && (atom.flags.w != 0xFFFFFFFFu)
        && (abs(f32(atom.flags.w) - hi_part) < 0.5);
    out.part_hi = select(0.0, 1.0, is_part_hi);
    let ao_mode = ao_u.grid_inv_span_mode.y;
    if (ao_mode > 0.5 && ao_mode < 1.5) {
        let cube = atom_ao_cubes[iid];
        let ax = unpack2x16float(cube.x);
        let ay = unpack2x16float(cube.y);
        let az = unpack2x16float(cube.z);
        out.ao_pos = vec3<f32>(ax.x, ay.x, az.x);
        out.ao_neg = vec3<f32>(ax.y, ay.y, az.y);
    } else {
        out.ao_pos = vec3<f32>(1.0);
        out.ao_neg = vec3<f32>(1.0);
    }
    return out;
}

struct FragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_atom(in: AtomVsOut) -> FragOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0 || in.radius <= 0.0) {
        discard;
    }

    let z_local = sqrt(max(0.0, 1.0 - r2));
    // (local_uv.x, local_uv.y, sqrt(1 - r2)) is already unit length.
    let n_view = vec3<f32>(in.local_uv.x, in.local_uv.y, z_local);
    let hit_view = in.view_center + n_view * in.radius;
    // Exact scalar WebGPU RH perspective depth (2 FMAs + 1 div instead of a 4x4 matmul).
    let ndc_z = (u.proj[2][2] * hit_view.z + u.proj[3][2]) / max(-hit_view.z, 1e-4);

    let key_l = u.light_dir.xyz;
    let fill_l = vec3<f32>(-0.5796, -0.3198, 0.7495);
    let view_dir = normalize(-hit_view);

    let ndl_key = max(dot(n_view, key_l), 0.0);
    let ndl_fill = max(dot(n_view, fill_l), 0.0);
    let half_v = normalize(key_l + view_dir);
    let is_space_fill = u.params.x < 0.5;
    let ao_mode = ao_u.grid_inv_span_mode.y;
    let need_n_world = (u.studio_params.x > 0.5) || (ao_mode > 0.5 && ao_mode < 1.5);
    var n_world = vec3<f32>(0.0, 0.0, 1.0);
    if (need_n_world) {
        // `inv_view` is an orthonormal rigid-body matrix, so the rotated normal stays unit length.
        n_world = (u.inv_view * vec4<f32>(n_view, 0.0)).xyz;
    }
    var world_hit = vec3<f32>(0.0);
    if (u.studio_params.x > 0.5) {
        world_hit = (u.inv_view * vec4<f32>(hit_view, 1.0)).xyz;
    }
    var ao = clamp(in.ao, 0.22, 1.0);
    if (ao_mode > 1.5) {
        ao = 1.0;
    } else if (ao_mode > 0.5) {
        // 3-instruction Valve 6-sided Ambient Cube directional lookup (evaluated per atom in
        // `cs_eval_atom_ao` — zero per-fragment texture taps or MLP loops!).
        let n2 = n_world * n_world;
        let ao_sel = select(in.ao_neg, in.ao_pos, n_world >= vec3<f32>(0.0));
        ao = dot(n2, ao_sel);
    }

    let is_dark = u.params.y > 0.5;
    let n_world_z = select(
        u.inv_view[0][2] * n_view.x + u.inv_view[1][2] * n_view.y + u.inv_view[2][2] * n_view.z,
        n_world.z,
        need_n_world,
    );
    let hemi_t = clamp(n_world_z * 0.5 + 0.5, 0.0, 1.0);

    // Linear-light studio shading calibrated directly to `pathtracer.wgsl` (sRGB -> linear albedo,
    // dielectric Fresnel, warm key + cool fill softboxes, studio dome indirect + multi-bounce AO
    // tint, and ACES Filmic tonemapping before hardware `Rgba8UnormSrgb` output).
    let albedo = srgb_to_linear(in.base_color);
    let ndv = max(dot(n_view, view_dir), 0.001);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    let rim = pow(1.0 - ndv, 2.2);

    let spec_pow = select(56.0, 32.0, is_space_fill);
    let spec_str = select(0.28, 0.15, is_space_fill) * (0.45 + fresnel * 1.35) * mix(0.15, 1.0, ao);
    let spec = pow(max(dot(n_view, half_v), 0.0), spec_pow) * spec_str;

    let env_col = select(
        mix(vec3<f32>(0.22, 0.24, 0.27), vec3<f32>(0.42, 0.46, 0.52), hemi_t),
        mix(vec3<f32>(0.07, 0.085, 0.115), vec3<f32>(0.22, 0.27, 0.35), hemi_t),
        is_dark,
    );
    // Multi-bounce colored AO approximation: crevices preserve chromatic bounce saturation.
    let ao_mb = mix(vec3<f32>(ao) * (vec3<f32>(0.55) + 0.45 * albedo), vec3<f32>(ao), ao);
    let diff_albedo = albedo * (1.0 - fresnel * 0.45);
    let key_col = vec3<f32>(1.04, 1.00, 0.94);
    let rim_col = vec3<f32>(0.74, 0.87, 1.08);
    let env_refl = env_col * (fresnel * 0.42 * mix(0.25, 1.0, ao));

    var col: vec3<f32>;
    if (u.studio_params.x > 0.5) {
        let shadow_vis = sample_studio_shadow(world_hit, n_world);
        let key_term = key_col * (0.82 * ndl_key * mix(0.18, 1.0, shadow_vis));
        let fill_term = rim_col * (0.24 * ndl_fill);
        let direct_occ = mix(0.32, 1.0, ao);
        let studio_spec = spec * mix(0.16, 1.20, shadow_vis);
        col = diff_albedo * (env_col * ao_mb + (key_term + fill_term) * direct_occ)
            + key_col * studio_spec
            + env_refl;
    } else {
        let key_term = key_col * (0.76 * ndl_key);
        let fill_term = rim_col * (0.24 * ndl_fill);
        let direct_occ = mix(0.30, 1.0, ao);
        col = diff_albedo * (env_col * ao_mb + (key_term + fill_term) * direct_occ)
            + key_col * spec
            + env_refl;
    }

    let has_overlay_rim = (in.state > 0.5) || (in.part_hi > 0.5);
    if (!has_overlay_rim) {
        // Crisp Goodsell / ChimeraX silhouette contour for sculptural clarity on dense vdW assemblies.
        let contour = select(0.18, 0.28, is_space_fill);
        col *= mix(1.0, 1.0 - contour, rim);
    }

    // ACES Filmic tonemapping matching `pathtracer.rs` (`1.05` studio exposure); hardware
    // `Rgba8UnormSrgb` performs the single linear -> sRGB encode.
    col = aces_filmic(col * 1.05);

    // Unified Lattice Optical Teal selection rim, DRC alert glow, bearing clearance glow,
    // or live reactive bond event marker (converted to linear so UI tokens match without ACES shift).
    if (in.state > 0.5 && in.state < 1.5) {
        col = mix(col, srgb_to_linear(u.selection_accent.rgb), clamp(rim * 0.9 + 0.16, 0.0, 1.0));
    } else if (in.state >= 1.5 && in.state < 2.5) {
        col = mix(col, srgb_to_linear(vec3<f32>(0.96, 0.24, 0.18)), clamp(rim * 0.85 + 0.20, 0.0, 1.0));
    } else if (in.state >= 2.5 && in.state < 3.5) {
        col = mix(col, srgb_to_linear(vec3<f32>(0.95, 0.70, 0.15)), clamp(rim * 0.75 + 0.15, 0.0, 1.0));
    } else if (in.state >= 3.5 && in.state < 4.5) {
        // Bearing clearance ideal vdW band (3.2–3.8 Å): crisp emerald interface glow.
        col = mix(col, srgb_to_linear(vec3<f32>(0.18, 0.86, 0.54)), clamp(rim * 0.82 + 0.22, 0.0, 1.0));
    } else if (in.state >= 4.5 && in.state < 5.5) {
        // Bearing clearance tight band (2.6–3.2 Å): amber warning interface glow.
        col = mix(col, srgb_to_linear(vec3<f32>(0.96, 0.68, 0.14)), clamp(rim * 0.85 + 0.26, 0.0, 1.0));
    } else if (in.state >= 5.5 && in.state < 6.5) {
        // Bearing clearance hard clash (< 2.6 Å): crimson interface alert glow.
        col = mix(col, srgb_to_linear(vec3<f32>(0.98, 0.20, 0.18)), clamp(rim * 0.90 + 0.30, 0.0, 1.0));
    } else if (in.state >= 6.5) {
        // Reactive covalent bond event marker (Place / Factory active transfer glow).
        col = mix(col, srgb_to_linear(vec3<f32>(0.16, 0.94, 0.68)), clamp(rim * 0.88 + 0.28, 0.0, 1.0));
    } else if (in.part_hi > 0.5) {
        // Subtle edge-only Optical Teal Fresnel silhouette rim for selected / context-clicked parts
        // (keeps CPK atom cores pure while clearly distinguishing the targeted subassembly).
        let part_rim = pow(1.0 - ndv, 1.75);
        col = mix(col, srgb_to_linear(u.selection_accent.rgb), clamp(part_rim * 0.84 + 0.06, 0.0, 0.92));
    }

    var out: FragOut;
    out.color = vec4<f32>(col, 1.0);
    out.depth = clamp(ndc_z, 0.0, 1.0);
    return out;
}

struct BondVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal_u: f32,
    @location(1) @interpolate(flat) base_color: vec3<f32>,
    @location(2) view_ray: vec3<f32>,
    @location(3) @interpolate(flat) va: vec3<f32>,
    @location(4) @interpolate(flat) vb: vec3<f32>,
    @location(5) @interpolate(flat) radius: f32,
    // 0.0 = billboard covalent bond, 1.0 = analytical 3D cone, 2.0 = analytical 3D capsule
    @location(6) @interpolate(flat) shape_kind: f32,
}

fn shade_machined_gizmo(base_lin: vec3<f32>, n_in: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let n = select(n_in, -n_in, dot(n_in, view_dir) < 0.0);
    let key_l = normalize(u.light_dir.xyz);
    let fill_l = normalize(vec3<f32>(-0.58, -0.32, 0.75));
    let ndl_key = max(dot(n, key_l), 0.0);
    let ndl_fill = max(dot(n, fill_l), 0.0);
    let half_v = normalize(key_l + view_dir);
    let spec = pow(max(dot(n, half_v), 0.0), 56.0) * 0.32;
    let rim = pow(1.0 - max(dot(n, view_dir), 0.0), 2.4);
    let shade = 0.20 + 0.74 * ndl_key + 0.24 * ndl_fill;
    var col = base_lin * shade + vec3<f32>(spec);
    col *= mix(1.0, 0.76, rim);
    return aces_filmic(col * 1.05);
}

@vertex
fn vs_bond(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> BondVsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let q = quad[vid];
    let b = bonds[iid];
    let pa_raw = b.a_pos.xyz;
    let pb_raw = b.b_pos.xyz;
    let pa = select(
        (part_transforms[b.part_ids.x] * vec4<f32>(pa_raw, 1.0)).xyz,
        pa_raw,
        b.part_ids.x == 0xFFFFFFFFu,
    );
    let pb = select(
        (part_transforms[b.part_ids.y] * vec4<f32>(pb_raw, 1.0)).xyz,
        pb_raw,
        b.part_ids.y == 0xFFFFFFFFu,
    );
    let mid = (pa + pb) * 0.5;
    let radius = b.a_pos.w;
    let shape_u = b.part_ids.w;
    let exempt = (u.params.z > 0.5) && (b.color.w > 0.5);
    let cutaway_active = u.clip_min.w > 0.5;

    var out: BondVsOut;
    let clipped = cutaway_active && !exempt && (
        mid.x < u.clip_min.x || mid.x > u.clip_max.x
        || mid.y < u.clip_min.y || mid.y > u.clip_max.y
        || mid.z < u.clip_min.z || mid.z > u.clip_max.z
    );
    if (radius <= 0.0 || clipped) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.normal_u = 0.0;
        out.base_color = vec3<f32>(0.0);
        out.view_ray = vec3<f32>(0.0, 0.0, -1.0);
        out.va = vec3<f32>(0.0);
        out.vb = vec3<f32>(0.0);
        out.radius = 0.0;
        out.shape_kind = 0.0;
        return out;
    }

    let va = (u.view * vec4<f32>(pa, 1.0)).xyz;
    let vb = (u.view * vec4<f32>(pb, 1.0)).xyz;
    out.va = va;
    out.vb = vb;
    out.radius = radius;
    var bond_ao_scale = b.b_pos.w;
    if (shape_u == 0u && ao_u.grid_inv_span_mode.y > 0.5 && ao_u.grid_inv_span_mode.y < 1.5) {
        let uvw = (mid - ao_u.grid_origin_voxel.xyz) * ao_u.grid_inv_span_mode.x;
        let v = textureSampleLevel(ao_volume, ao_sampler, uvw, 0.0);
        let occ = clamp(1.0 - 0.52 * v.y - 0.48 * v.z, 0.18, 1.0);
        bond_ao_scale *= mix(0.35, 1.0, occ);
    }
    out.base_color = srgb_to_linear(b.color.xyz) * bond_ao_scale;

    if (shape_u == 1u || shape_u == 2u) {
        let near_z = max(u.clip_max.w, 0.05);
        let pad_a = vec3<f32>(radius * 1.06, radius * 1.06, radius * 1.06);
        let pad_b = select(
            vec3<f32>(radius * 0.14, radius * 0.14, radius * 0.14),
            pad_a,
            shape_u == 2u,
        );
        let bmin = min(va - pad_a, vb - pad_b);
        let bmax = max(va + pad_a, vb + pad_b);
        if (bmin.z >= -near_z) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            out.normal_u = 0.0;
            out.view_ray = vec3<f32>(0.0, 0.0, -1.0);
            out.shape_kind = f32(shape_u);
            return out;
        }
        let z_front = min(bmax.z, -near_z - 0.02);
        let z_back = min(bmin.z, z_front);
        let cam_inside = bmin.x <= near_z && bmax.x >= -near_z
            && bmin.y <= near_z && bmax.y >= -near_z
            && bmax.z >= -near_z - 0.05;

        var ndc_min = vec2<f32>(1e9, 1e9);
        var ndc_max = vec2<f32>(-1e9, -1e9);
        if (cam_inside) {
            ndc_min = vec2<f32>(-1.02, -1.02);
            ndc_max = vec2<f32>(1.02, 1.02);
        } else {
            for (var c = 0u; c < 8u; c = c + 1u) {
                let cx = select(bmin.x, bmax.x, (c & 1u) != 0u);
                let cy = select(bmin.y, bmax.y, (c & 2u) != 0u);
                let cz = select(z_back, z_front, (c & 4u) != 0u);
                let cp = u.proj * vec4<f32>(cx, cy, cz, 1.0);
                let ndc = cp.xy / max(cp.w, 1e-5);
                ndc_min = min(ndc_min, ndc);
                ndc_max = max(ndc_max, ndc);
            }
            ndc_min = clamp(ndc_min - vec2<f32>(0.004, 0.004), vec2<f32>(-1.2), vec2<f32>(1.2));
            ndc_max = clamp(ndc_max + vec2<f32>(0.004, 0.004), vec2<f32>(-1.2), vec2<f32>(1.2));
        }

        let nx = mix(ndc_min.x, ndc_max.x, q.x);
        let ny = mix(ndc_min.y, ndc_max.y, q.y * 0.5 + 0.5);
        let vx = nx * (-z_front) / max(u.proj[0][0], 1e-5);
        let vy = ny * (-z_front) / max(u.proj[1][1], 1e-5);
        let view_p = vec3<f32>(vx, vy, z_front);

        out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
        out.normal_u = q.y;
        out.view_ray = view_p;
        out.shape_kind = f32(shape_u);
        return out;
    }

    let axis = vb - va;
    let side_2d = normalize(vec2<f32>(-axis.y, axis.x) + vec2<f32>(1e-5, 0.0));
    let offset_v = vec3<f32>(side_2d.x * q.y * radius, side_2d.y * q.y * radius, 0.0);
    let view_p = mix(va, vb, q.x) + offset_v;

    out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
    out.normal_u = q.y;
    out.view_ray = view_p;
    out.shape_kind = 0.0;
    return out;
}

@fragment
fn fs_bond(in: BondVsOut) -> FragOut {
    var out: FragOut;
    if (in.shape_kind > 1.5) {
        // Exact analytical ray-traced 3D solid capsule (cylinder + hemispherical end-caps).
        let rd = normalize(in.view_ray);
        let pa = in.va;
        let pb = in.vb;
        let r = in.radius;
        let r2 = r * r;
        let ba = pb - pa;
        let oa = -pa;
        let baba = dot(ba, ba);
        let near_t = max(u.clip_max.w, 0.05) / max(-rd.z, 1e-4);

        var best_t = 1e9;
        var best_n = vec3<f32>(0.0, 0.0, 1.0);

        if (baba > 1e-8) {
            let bard = dot(ba, rd);
            let baoa = dot(ba, oa);
            let rdoa = dot(rd, oa);
            let oaoa = dot(oa, oa);
            let a = baba - bard * bard;
            let b = baba * rdoa - baoa * bard;
            let c = baba * oaoa - baoa * baoa - r2 * baba;
            let disc = b * b - a * c;
            if (disc >= 0.0 && a > 1e-8) {
                let t = (-b - sqrt(disc)) / a;
                let y = baoa + t * bard;
                if (t > near_t && t < best_t && y >= 0.0 && y <= baba) {
                    let hit_p = rd * t;
                    let axis_p = pa + ba * (y / baba);
                    best_t = t;
                    best_n = normalize(hit_p - axis_p);
                }
            }
        }

        // Hemispherical end-caps at `pa` and `pb` (union guarantees seamless rounded joints).
        for (var k = 0u; k < 2u; k = k + 1u) {
            let cap_c = select(pb, pa, k == 0u);
            let oc = -cap_c;
            let b = dot(rd, oc);
            let c = dot(oc, oc) - r2;
            let disc = b * b - c;
            if (disc >= 0.0) {
                let t = -b - sqrt(disc);
                if (t > near_t && t < best_t) {
                    let hit_p = rd * t;
                    best_t = t;
                    best_n = normalize(hit_p - cap_c);
                }
            }
        }

        if (best_t > 1e8) {
            discard;
        }

        let hit_p = rd * best_t;
        let col = shade_machined_gizmo(in.base_color, best_n, -rd);
        let ndc_z = (u.proj[2][2] * hit_p.z + u.proj[3][2]) / max(-hit_p.z, 1e-4);
        out.color = vec4<f32>(col, 1.0);
        out.depth = clamp(ndc_z, 0.0, 1.0);
        return out;
    }

    if (in.shape_kind > 0.5) {
        // Exact analytical ray-traced 3D solid machined cone + circular base cap in view space.
        let rd = normalize(in.view_ray);
        let base_c = in.va;
        let apex = in.vb;
        let r = in.radius;
        let axis_vec = base_c - apex;
        let h = length(axis_vec);
        if (h < 1e-4) {
            discard;
        }
        let v = axis_vec / h;
        let cos2 = (h * h) / (h * h + r * r);
        let near_t = max(u.clip_max.w, 0.05) / max(-rd.z, 1e-4);

        let co = -apex;
        let dv = dot(rd, v);
        let cov = dot(co, v);
        let qa = dv * dv - cos2;
        let qb = 2.0 * (dv * cov - dot(rd, co) * cos2);
        let qc = cov * cov - dot(co, co) * cos2;

        var best_t = 1e9;
        var best_n = vec3<f32>(0.0, 0.0, 1.0);

        if (abs(qa) > 1e-6) {
            let disc = qb * qb - 4.0 * qa * qc;
            if (disc >= 0.0) {
                let sdisc = sqrt(disc);
                let inv2a = 0.5 / qa;
                let t0 = (-qb - sdisc) * inv2a;
                let t1 = (-qb + sdisc) * inv2a;
                for (var k = 0u; k < 2u; k = k + 1u) {
                    let t = select(t1, t0, k == 0u);
                    if (t > near_t && t < best_t) {
                        let p = rd * t;
                        let ap = p - apex;
                        let m = dot(ap, v);
                        if (m >= 0.0 && m <= h) {
                            let radial = ap - v * m;
                            let rlen = length(radial);
                            if (rlen > 1e-5) {
                                let n = normalize((radial / rlen) * h - v * r);
                                best_t = t;
                                best_n = select(n, -n, dot(n, rd) > 0.0);
                            }
                        }
                    }
                }
            }
        } else if (abs(qb) > 1e-6) {
            let t = -qc / qb;
            if (t > near_t && t < best_t) {
                let p = rd * t;
                let ap = p - apex;
                let m = dot(ap, v);
                if (m >= 0.0 && m <= h) {
                    let radial = ap - v * m;
                    let rlen = length(radial);
                    if (rlen > 1e-5) {
                        let n = normalize((radial / rlen) * h - v * r);
                        best_t = t;
                        best_n = select(n, -n, dot(n, rd) > 0.0);
                    }
                }
            }
        }

        // Circular base cap disk at `base_c` with outward normal `v`.
        if (abs(dv) > 1e-5) {
            let t_cap = dot(base_c, v) / dv;
            if (t_cap > near_t && t_cap < best_t) {
                let p_cap = rd * t_cap;
                let d_base = p_cap - base_c;
                if (dot(d_base, d_base) <= r * r) {
                    best_t = t_cap;
                    best_n = select(v, -v, dv > 0.0);
                }
            }
        }

        if (best_t > 1e8) {
            discard;
        }

        let hit_p = rd * best_t;
        let col = shade_machined_gizmo(in.base_color, best_n, -rd);
        let ndc_z = (u.proj[2][2] * hit_p.z + u.proj[3][2]) / max(-hit_p.z, 1e-4);
        out.color = vec4<f32>(col, 1.0);
        out.depth = clamp(ndc_z, 0.0, 1.0);
        return out;
    }

    let shade = sqrt(max(0.15, 1.0 - in.normal_u * in.normal_u));
    var col = in.base_color * (0.22 + 0.78 * shade);
    if (u.studio_params.x > 0.5) {
        let world_hit = (u.inv_view * vec4<f32>(in.view_ray, 1.0)).xyz;
        let vis = sample_studio_shadow(world_hit, vec3<f32>(0.0, 0.0, 1.0));
        col *= mix(0.32, 1.05, vis);
    }
    col = aces_filmic(col * 1.05);
    let clip_p = u.proj * vec4<f32>(in.view_ray, 1.0);
    out.color = vec4<f32>(col, 1.0);
    out.depth = clamp(clip_p.z / clip_p.w, 0.0, 1.0);
    return out;
}

// ============================================================================
// Analytical 3D Torus-Arc Gizmo Impostor (zero polygonization at arbitrary zoom)
// ============================================================================

struct GizmoArcVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_ray: vec3<f32>,
    @location(1) @interpolate(flat) center_major: vec4<f32>,
    @location(2) @interpolate(flat) u_minor: vec4<f32>,
    @location(3) @interpolate(flat) v_sin: vec4<f32>,
    @location(4) @interpolate(flat) axis_cos: vec4<f32>,
    @location(5) @interpolate(flat) color: vec4<f32>,
}

fn arc_closest_point(p: vec3<f32>, major_r: f32, sin_a: f32, cos_a: f32) -> vec3<f32> {
    let rho = length(p.xy);
    if (p.x >= rho * cos_a) {
        let dir_xy = select(vec2<f32>(1.0, 0.0), p.xy / rho, rho > 1e-6);
        return vec3<f32>(dir_xy * major_r, 0.0);
    }
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    return vec3<f32>(major_r * cos_a, sy * major_r * sin_a, 0.0);
}

@vertex
fn vs_gizmo_arc(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> GizmoArcVsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let q = quad[vid];
    let arc = gizmo_arcs[iid];
    let major_r = arc.center_major_r.w;
    let minor_r = arc.axis_minor_r.w;

    var out: GizmoArcVsOut;
    if (major_r <= 0.0 || minor_r <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.view_ray = vec3<f32>(0.0, 0.0, -1.0);
        out.center_major = vec4<f32>(0.0);
        out.u_minor = vec4<f32>(0.0);
        out.v_sin = vec4<f32>(0.0);
        out.axis_cos = vec4<f32>(0.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let axis_w = normalize(arc.axis_minor_r.xyz);
    let u_w = normalize(arc.mid_dir_half_angle.xyz);
    let v_w = normalize(cross(axis_w, u_w));
    let c_v = (u.view * vec4<f32>(arc.center_major_r.xyz, 1.0)).xyz;
    let u_v = normalize((u.view * vec4<f32>(u_w, 0.0)).xyz);
    let v_v = normalize((u.view * vec4<f32>(v_w, 0.0)).xyz);
    let ax_v = normalize((u.view * vec4<f32>(axis_w, 0.0)).xyz);

    let half_ang = clamp(arc.mid_dir_half_angle.w, 0.01, 3.1415927);
    let near_z = max(u.clip_max.w, 0.05);
    let ext_xy = (major_r + minor_r) * 1.03;
    let ext_z = minor_r * 1.08;

    // Project tight 8-corner oriented bounding box (OBB) of the torus arc into NDC.
    var min_z = 1e9;
    var max_z = -1e9;
    var ndc_min = vec2<f32>(1e9, 1e9);
    var ndc_max = vec2<f32>(-1e9, -1e9);
    for (var c = 0u; c < 8u; c = c + 1u) {
        let sx = select(-ext_xy, ext_xy, (c & 1u) != 0u);
        let sy = select(-ext_xy, ext_xy, (c & 2u) != 0u);
        let sz = select(-ext_z, ext_z, (c & 4u) != 0u);
        let corner_v = c_v + u_v * sx + v_v * sy + ax_v * sz;
        min_z = min(min_z, corner_v.z);
        max_z = max(max_z, corner_v.z);
        let clamped_v = vec3<f32>(corner_v.xy, min(corner_v.z, -near_z - 0.01));
        let cp = u.proj * vec4<f32>(clamped_v, 1.0);
        let ndc = cp.xy / max(cp.w, 1e-5);
        ndc_min = min(ndc_min, ndc);
        ndc_max = max(ndc_max, ndc);
    }

    if (min_z >= -near_z) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.view_ray = vec3<f32>(0.0, 0.0, -1.0);
        out.center_major = vec4<f32>(0.0);
        out.u_minor = vec4<f32>(0.0);
        out.v_sin = vec4<f32>(0.0);
        out.axis_cos = vec4<f32>(0.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let cam_l = vec3<f32>(dot(-c_v, u_v), dot(-c_v, v_v), dot(-c_v, ax_v));
    let cam_near_obb = abs(cam_l.x) <= ext_xy + near_z * 2.0
        && abs(cam_l.y) <= ext_xy + near_z * 2.0
        && abs(cam_l.z) <= ext_z + near_z * 2.0;
    if (cam_near_obb || max_z >= -near_z) {
        ndc_min = vec2<f32>(-1.02, -1.02);
        ndc_max = vec2<f32>(1.02, 1.02);
    } else {
        ndc_min = clamp(ndc_min - vec2<f32>(0.004, 0.004), vec2<f32>(-1.2), vec2<f32>(1.2));
        ndc_max = clamp(ndc_max + vec2<f32>(0.004, 0.004), vec2<f32>(-1.2), vec2<f32>(1.2));
    }

    let z_front = min(max_z, -near_z - 0.02);
    let nx = mix(ndc_min.x, ndc_max.x, q.x);
    let ny = mix(ndc_min.y, ndc_max.y, q.y);
    let vx = nx * (-z_front) / max(u.proj[0][0], 1e-5);
    let vy = ny * (-z_front) / max(u.proj[1][1], 1e-5);
    let view_p = vec3<f32>(vx, vy, z_front);

    out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
    out.view_ray = view_p;
    out.center_major = vec4<f32>(c_v, major_r);
    out.u_minor = vec4<f32>(u_v, minor_r);
    out.v_sin = vec4<f32>(v_v, sin(half_ang));
    out.axis_cos = vec4<f32>(ax_v, cos(half_ang));
    out.color = arc.color;
    return out;
}

@fragment
fn fs_gizmo_arc(in: GizmoArcVsOut) -> FragOut {
    let rd_v = normalize(in.view_ray);
    let c_v = in.center_major.xyz;
    let major_r = in.center_major.w;
    let u_v = in.u_minor.xyz;
    let minor_r = in.u_minor.w;
    let v_v = in.v_sin.xyz;
    let sin_a = in.v_sin.w;
    let ax_v = in.axis_cos.xyz;
    let cos_a = in.axis_cos.w;

    let ro_rel = -c_v;
    let ro = vec3<f32>(dot(ro_rel, u_v), dot(ro_rel, v_v), dot(ro_rel, ax_v));
    let rd = normalize(vec3<f32>(dot(rd_v, u_v), dot(rd_v, v_v), dot(rd_v, ax_v)));

    // Exact ray-AABB slab intersection in the arc's tight local frame.
    let box_ext = vec3<f32>(major_r + minor_r * 1.05, major_r + minor_r * 1.05, minor_r * 1.05);
    let safe_rd = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let inv_d = 1.0 / safe_rd;
    let t0 = (-box_ext - ro) * inv_d;
    let t1 = (box_ext - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_near = max(max(tmin.x, tmin.y), tmin.z);
    let t_far = min(min(tmax.x, tmax.y), tmax.z);
    let near_t = max(u.clip_max.w, 0.05) / max(-rd_v.z, 1e-4);
    let t_start = max(t_near, near_t);
    if (t_far < t_start) {
        discard;
    }

    // Exact Euclidean sphere tracing against the capped torus SDF (converges in ~4–12 steps).
    var t = t_start;
    var hit = false;
    var hit_l = vec3<f32>(0.0);
    let eps = max(minor_r * 0.0015, 1e-4);
    for (var step = 0u; step < 48u; step = step + 1u) {
        let p = ro + rd * t;
        let cp = arc_closest_point(p, major_r, sin_a, cos_a);
        let d = length(p - cp) - minor_r;
        if (d <= eps) {
            hit = true;
            hit_l = p;
            break;
        }
        t = t + d;
        if (t > t_far) {
            break;
        }
    }
    if (!hit) {
        discard;
    }

    let cp = arc_closest_point(hit_l, major_r, sin_a, cos_a);
    let n_local = normalize(hit_l - cp);
    let n_view = normalize(u_v * n_local.x + v_v * n_local.y + ax_v * n_local.z);
    let hit_view = rd_v * t;
    let col = shade_machined_gizmo(srgb_to_linear(in.color.rgb), n_view, -rd_v);
    let ndc_z = (u.proj[2][2] * hit_view.z + u.proj[3][2]) / max(-hit_view.z, 1e-4);

    var out: FragOut;
    out.color = vec4<f32>(col, 1.0);
    out.depth = clamp(ndc_z, 0.0, 1.0);
    return out;
}

// ============================================================================
// Opt-in Studio Directional Depth Shadow Pass (exact analytical sphere depth)
// ============================================================================

struct AtomShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) light_center_z: f32,
    @location(2) radius: f32,
}

@vertex
fn vs_atom_shadow(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> AtomShadowVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];
    let atom = atoms[iid];
    var world_pos = atom.pos_radius.xyz;
    if (atom.flags.w != 0xFFFFFFFFu) {
        let part_m = part_transforms[atom.flags.w];
        world_pos = (part_m * vec4<f32>(atom.pos_radius.xyz, 1.0)).xyz;
    }
    let r = atom.pos_radius.w;
    let exempt = (u.params.z > 0.5) && (atom.flags.y != 0u);
    let is_space_fill = u.params.x < 0.5;
    let cutaway_active = u.clip_min.w > 0.5;

    var out: AtomShadowVsOut;
    let clipped = cutaway_active && !exempt && (
        world_pos.x < u.clip_min.x || world_pos.x > u.clip_max.x
        || world_pos.y < u.clip_min.y || world_pos.y > u.clip_max.y
        || world_pos.z < u.clip_min.z || world_pos.z > u.clip_max.z
    );
    let interior_culled = is_space_fill
        && (atom.flags.x == 0u)
        && (atom.flags.z != 0u)
        && (exempt || !cutaway_active || (
            world_pos.x < u.clip_max.x - 4.0
            && world_pos.y < u.clip_max.y - 4.0
            && world_pos.z < u.clip_max.z - 4.0
        ));
    if (r <= 0.0 || clipped || interior_culled) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(0.0);
        out.light_center_z = 0.0;
        out.radius = 0.0;
        return out;
    }

    let light_c = (u.light_view * vec4<f32>(world_pos, 1.0)).xyz;
    let quad_r = r * 1.02;
    let light_p = light_c + vec3<f32>(corner.x * quad_r, corner.y * quad_r, 0.0);
    out.clip_pos = u.light_proj * vec4<f32>(light_p, 1.0);
    out.local_uv = corner * 1.02;
    out.light_center_z = light_c.z;
    out.radius = r;
    return out;
}

@fragment
fn fs_atom_shadow(in: AtomShadowVsOut) -> @builtin(frag_depth) f32 {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0 || in.radius <= 0.0) {
        discard;
    }
    let z_local = sqrt(max(0.0, 1.0 - r2));
    let hit_z = in.light_center_z + z_local * in.radius;
    let ndc_z = u.light_proj[2][2] * hit_z + u.light_proj[3][2];
    return clamp(ndc_z, 0.0, 1.0);
}

@vertex
fn vs_bond_shadow(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> @builtin(position) vec4<f32> {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let q = quad[vid];
    let b = bonds[iid];
    // Skip world-space overlays (gizmos, calipers, clearance beams) from casting shadows onto atoms.
    if (b.part_ids.x == 0xFFFFFFFFu || b.part_ids.y == 0xFFFFFFFFu || b.part_ids.w != 0u) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let pa = (part_transforms[b.part_ids.x] * vec4<f32>(b.a_pos.xyz, 1.0)).xyz;
    let pb = (part_transforms[b.part_ids.y] * vec4<f32>(b.b_pos.xyz, 1.0)).xyz;
    let mid = (pa + pb) * 0.5;
    let radius = b.a_pos.w;
    let exempt = (u.params.z > 0.5) && (b.color.w > 0.5);
    let cutaway_active = u.clip_min.w > 0.5;
    let clipped = cutaway_active && !exempt && (
        mid.x < u.clip_min.x || mid.x > u.clip_max.x
        || mid.y < u.clip_min.y || mid.y > u.clip_max.y
        || mid.z < u.clip_min.z || mid.z > u.clip_max.z
    );
    if (radius <= 0.0 || clipped) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let la = (u.light_view * vec4<f32>(pa, 1.0)).xyz;
    let lb = (u.light_view * vec4<f32>(pb, 1.0)).xyz;
    let axis = lb - la;
    let side_2d = normalize(vec2<f32>(-axis.y, axis.x) + vec2<f32>(1e-5, 0.0));
    let lp = mix(la, lb, q.x) + vec3<f32>(side_2d.x * q.y * radius, side_2d.y * q.y * radius, 0.0);
    return u.light_proj * vec4<f32>(lp, 1.0);
}

@fragment
fn fs_bond_shadow() {
}

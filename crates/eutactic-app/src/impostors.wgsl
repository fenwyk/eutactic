// Analytical ray-sphere & ray-cylinder impostor shader for eutactic-app (wgpu 31 / WebGPU).

struct Uniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    clip_min: vec4<f32>,
    clip_max: vec4<f32>,
    light_dir: vec4<f32>,
    // x = lens (0=CPK, 1=Part, 2=Clearance, 3=DRC), y = is_dark, z = selected_atom (bitcast u32 or -1), w = bond_radius
    params: vec4<f32>,
}

struct GpuAtom {
    // xyz = world position (Å), w = display radius (Å)
    pos_radius: vec4<f32>,
    // xyz = base RGB color for active lens, w = highlight weight (0=normal, 1=selected, 2=drc_error, 3=drc_warn)
    color_state: vec4<f32>,
}

struct GpuBond {
    a_pos: vec4<f32>, // xyz = start, w = radius
    b_pos: vec4<f32>, // xyz = end, w = dim factor
    color: vec4<f32>, // rgb = tint, a = unused
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> atoms: array<GpuAtom>;
@group(0) @binding(2) var<storage, read> bonds: array<GpuBond>;

struct AtomVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) view_center: vec3<f32>,
    @location(2) radius: f32,
    @location(3) base_color: vec3<f32>,
    @location(4) state: f32,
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
    let world_pos = atom.pos_radius.xyz;
    let r = atom.pos_radius.w;

    var out: AtomVsOut;
    // Clip outside cutaway planes by collapsing quad offscreen.
    if (r <= 0.0
        || world_pos.x < u.clip_min.x || world_pos.x > u.clip_max.x
        || world_pos.y < u.clip_min.y || world_pos.y > u.clip_max.y
        || world_pos.z < u.clip_min.z || world_pos.z > u.clip_max.z) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local_uv = vec2<f32>(0.0);
        out.view_center = vec3<f32>(0.0);
        out.radius = 0.0;
        out.base_color = vec3<f32>(0.0);
        out.state = 0.0;
        return out;
    }

    let view_c = (u.view * vec4<f32>(world_pos, 1.0)).xyz;
    // Slight 1.15x billboard margin prevents perspective grazing clip.
    let quad_r = r * 1.15;
    let view_p = view_c + vec3<f32>(corner.x * quad_r, corner.y * quad_r, 0.0);
    out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
    out.local_uv = corner * 1.15;
    out.view_center = view_c;
    out.radius = r;
    out.base_color = atom.color_state.xyz;
    out.state = atom.color_state.w;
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
    let n_view = normalize(vec3<f32>(in.local_uv.x, in.local_uv.y, z_local));
    let hit_view = in.view_center + n_view * in.radius;
    let clip = u.proj * vec4<f32>(hit_view, 1.0);
    let ndc_z = clip.z / clip.w;

    let key_l = normalize((u.view * vec4<f32>(u.light_dir.xyz, 0.0)).xyz);
    let fill_l = normalize(vec3<f32>(-0.55, -0.35, 0.75));
    let view_dir = normalize(-hit_view);

    let ndl_key = max(dot(n_view, key_l), 0.0);
    let ndl_fill = max(dot(n_view, fill_l), 0.0);
    let half_v = normalize(key_l + view_dir);
    let spec = pow(max(dot(n_view, half_v), 0.0), 40.0) * 0.32;
    let rim = pow(1.0 - max(dot(n_view, view_dir), 0.0), 2.4);

    let ambient = select(0.32, 0.24, u.params.y > 0.5);
    var col = in.base_color * (ambient + 0.68 * ndl_key + 0.22 * ndl_fill) + vec3<f32>(spec);

    // Selection blue rim or DRC alert glow.
    if (in.state > 0.5 && in.state < 1.5) {
        col = mix(col, vec3<f32>(0.22, 0.56, 1.0), clamp(rim * 0.9 + 0.15, 0.0, 1.0));
    } else if (in.state >= 1.5 && in.state < 2.5) {
        col = mix(col, vec3<f32>(0.96, 0.24, 0.18), clamp(rim * 0.85 + 0.20, 0.0, 1.0));
    } else if (in.state >= 2.5) {
        col = mix(col, vec3<f32>(0.95, 0.70, 0.15), clamp(rim * 0.75 + 0.15, 0.0, 1.0));
    } else {
        // Subtle crisp silhouette occlusion for depth separation in dense crystals.
        col *= mix(1.0, 0.82, rim * 0.65);
    }

    var out: FragOut;
    out.color = vec4<f32>(col, 1.0);
    out.depth = clamp(ndc_z, 0.0, 1.0);
    return out;
}

struct BondVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal_u: f32,
    @location(1) base_color: vec3<f32>,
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
    let pa = b.a_pos.xyz;
    let pb = b.b_pos.xyz;
    let mid = (pa + pb) * 0.5;
    let radius = b.a_pos.w;

    var out: BondVsOut;
    if (radius <= 0.0
        || mid.x < u.clip_min.x || mid.x > u.clip_max.x
        || mid.y < u.clip_min.y || mid.y > u.clip_max.y
        || mid.z < u.clip_min.z || mid.z > u.clip_max.z) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.normal_u = 0.0;
        out.base_color = vec3<f32>(0.0);
        return out;
    }

    let va = (u.view * vec4<f32>(pa, 1.0)).xyz;
    let vb = (u.view * vec4<f32>(pb, 1.0)).xyz;
    let axis = vb - va;
    let side_2d = normalize(vec2<f32>(-axis.y, axis.x) + vec2<f32>(1e-5, 0.0));
    let offset_v = vec3<f32>(side_2d.x * q.y * radius, side_2d.y * q.y * radius, 0.0);
    let view_p = mix(va, vb, q.x) + offset_v;

    out.clip_pos = u.proj * vec4<f32>(view_p, 1.0);
    out.normal_u = q.y;
    out.base_color = b.color.xyz * b.b_pos.w;
    return out;
}

@fragment
fn fs_bond(in: BondVsOut) -> @location(0) vec4<f32> {
    let shade = sqrt(max(0.15, 1.0 - in.normal_u * in.normal_u));
    let col = in.base_color * (0.38 + 0.62 * shade);
    return vec4<f32>(col, 1.0);
}

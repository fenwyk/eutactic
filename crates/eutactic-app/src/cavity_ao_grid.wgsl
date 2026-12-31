// Live multi-scale 64^3 3D atom-occupancy volume builder & per-atom 6-pole Ambient Cube
// neural evaluator for Learned Multi-Bounce Cavity AO.
// Runs in 100% Core WebGPU WGSL (zero extensions, <= 3 storage buffers per pass, wasm32-clean).
//
// Pass 1 (`cs_clear_grid`):    zeroes the 64^3 atomic fixed-point occupancy grid.
// Pass 2 (`cs_splat_atoms`):   reads live `atoms` + `part_transforms`, respects active cutaways,
//                              and trilinearly splats physical volume fraction `(4/3 pi r^3)/h^3`.
// Pass 3 (`cs_blur_x`):        converts raw occupancy to smooth saturation `1 - exp(-1.6*occ)`
//                              and computes 4-scale 1D Gaussian blurs along X into `buf_x`.
// Pass 4 (`cs_blur_y`):        separable 1D Gaussian blurs along Y into `buf_y`.
// Pass 5 (`cs_blur_z`):        separable 1D Gaussian blurs along Z, zeroes outer boundary shell,
//                              and packs `Rgba8Unorm` voxels into a 1 MiB staging buffer copied
//                              into the 64^3 3D texture (avoids 3D storage textures, working
//                              uniformly across Metal, Vulkan, WebGPU, and GLES/llvmpipe).
// Pass 6 (`cs_eval_atom_ao`):  evaluates the 2.58 KB directional neural MLP at 6 surface poles
//                              `c +/- r*(X,Y,Z)` per visible atom and packs Valve's 6-sided
//                              Ambient Cube (`6 x f16` in `vec4<u32>`), reducing `fs_atom` to
//                              3 instructions and zero texture fetches (locked 60-240 fps!).

const GRID_N: u32 = 64u;
const GRID_N_I32: i32 = 64;
const GRID_VOXELS: u32 = 262144u; // 64 * 64 * 64
const FIXED_SCALE: f32 = 4096.0;

struct GridUniforms {
    // xyz = world origin of voxel (0,0,0) corner (Å), w = isotropic voxel size h (Å)
    origin_voxel: vec4<f32>,
    // xyz = clip_min (Å), w = cutaway_active (>0.5 when any slice < 1.0)
    clip_min: vec4<f32>,
    // xyz = clip_max (Å), w = cut_housing_only (>0.5 = exempt mobile parts)
    clip_max: vec4<f32>,
    // x = primary atom count, y = fluid_tail_offset, z = fluid_site_count, w = is_space_fill (0/1)
    counts: vec4<u32>,
}

struct CavityAoUniforms {
    // xyz = grid_origin (Å), w = isotropic voxel size h (Å)
    grid_origin_voxel: vec4<f32>,
    // x = 1 / (64 * h), y = mode (0=ClassicCpu, 1=Neural, 2=Off), z = ao_min, w = ao_max
    grid_inv_span_mode: vec4<f32>,
    w1: array<vec4<f32>, 128>,
    b1: array<vec4<f32>, 8>,
    w2: array<vec4<f32>, 128>,
    b2: array<vec4<f32>, 4>,
    w3: array<vec4<f32>, 4>,
    // x = b3, y = leaky_relu_slope, z/w = 0
    b3_slope_pad: vec4<f32>,
}

struct GpuAtom {
    pos_radius: vec4<f32>,
    color_ao: vec4<f32>,
    flags: vec4<u32>,
}

fn voxel_index(x: u32, y: u32, z: u32) -> u32 {
    return (z * GRID_N + y) * GRID_N + x;
}

// ---------------------------------------------------------------------------
// Pass 1: Clear 64^3 atomic occupancy grid
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read_write> clear_occ: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cs_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < GRID_VOXELS) {
        atomicStore(&clear_occ[idx], 0u);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Splat visible live-posed atoms (plus optional fluid sites) into 64^3
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> gu: GridUniforms;
@group(0) @binding(1) var<storage, read> splat_atoms: array<GpuAtom>;
@group(0) @binding(2) var<storage, read> splat_transforms: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read_write> splat_occ: array<atomic<u32>>;

fn splat_one_atom(atom: GpuAtom) {
    let r = atom.pos_radius.w;
    if (r <= 0.0) {
        return;
    }
    var world_pos = atom.pos_radius.xyz;
    if (atom.flags.w != 0xFFFFFFFFu) {
        let part_m = splat_transforms[atom.flags.w];
        world_pos = (part_m * vec4<f32>(world_pos, 1.0)).xyz;
    }
    let cutaway_active = gu.clip_min.w > 0.5;
    let exempt = (gu.clip_max.w > 0.5) && (atom.flags.y != 0u);
    if (cutaway_active && !exempt) {
        if (world_pos.x < gu.clip_min.x || world_pos.x > gu.clip_max.x
            || world_pos.y < gu.clip_min.y || world_pos.y > gu.clip_max.y
            || world_pos.z < gu.clip_min.z || world_pos.z > gu.clip_max.z)
        {
            return;
        }
    }

    let h = max(gu.origin_voxel.w, 0.25);
    let inv_h = 1.0 / h;
    let rh = r * inv_h;
    let mass = min(4.1887903 * rh * rh * rh, 12.0);
    if (mass <= 1e-6) {
        return;
    }

    let u = (world_pos - gu.origin_voxel.xyz) * inv_h - vec3<f32>(0.5);
    let base = vec3<i32>(floor(u));
    let f = u - vec3<f32>(base);

    for (var dz: i32 = 0; dz <= 1; dz = dz + 1) {
        let iz = base.z + dz;
        if (iz <= 0 || iz >= GRID_N_I32 - 1) {
            continue;
        }
        let wz = select(1.0 - f.z, f.z, dz == 1);
        for (var dy: i32 = 0; dy <= 1; dy = dy + 1) {
            let iy = base.y + dy;
            if (iy <= 0 || iy >= GRID_N_I32 - 1) {
                continue;
            }
            let wyz = wz * select(1.0 - f.y, f.y, dy == 1);
            for (var dx: i32 = 0; dx <= 1; dx = dx + 1) {
                let ix = base.x + dx;
                if (ix <= 0 || ix >= GRID_N_I32 - 1) {
                    continue;
                }
                let w = wyz * select(1.0 - f.x, f.x, dx == 1);
                let q = u32(max(0.0, round(mass * w * FIXED_SCALE)));
                if (q > 0u) {
                    atomicAdd(&splat_occ[voxel_index(u32(ix), u32(iy), u32(iz))], q);
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn cs_splat_atoms(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let primary = gu.counts.x;
    let fluid_count = gu.counts.z;
    if (idx < primary) {
        splat_one_atom(splat_atoms[idx]);
    } else if (idx < primary + fluid_count) {
        let fluid_idx = gu.counts.y + (idx - primary);
        splat_one_atom(splat_atoms[fluid_idx]);
    }
}

// ---------------------------------------------------------------------------
// Separable 1D Gaussian kernel helpers matching CPU reference identically
// ---------------------------------------------------------------------------

fn weight_g(d: i32) -> f32 {
    switch (abs(d)) {
        case 0: { return 0.2659615; }
        case 1: { return 0.2129653; }
        case 2: { return 0.1093400; }
        case 3: { return 0.0359940; }
        default: { return 0.0; }
    }
}

fn weight_b(d: i32) -> f32 {
    switch (abs(d)) {
        case 0: { return 0.1301982; }
        case 1: { return 0.1239891; }
        case 2: { return 0.1070970; }
        case 3: { return 0.0839100; }
        case 4: { return 0.0596414; }
        case 5: { return 0.0384627; }
        case 6: { return 0.0225025; }
        default: { return 0.0; }
    }
}

fn weight_a(step_idx: i32) -> f32 {
    switch (abs(step_idx)) {
        case 0: { return 0.1369546; }
        case 1: { return 0.1295524; }
        case 2: { return 0.1096654; }
        case 3: { return 0.0830679; }
        case 4: { return 0.0563011; }
        case 5: { return 0.0341447; }
        case 6: { return 0.0187912; }
        default: { return 0.0; }
    }
}

fn clamp_coord(c: i32) -> u32 {
    return u32(clamp(c, 0, GRID_N_I32 - 1));
}

// ---------------------------------------------------------------------------
// Pass 3: Convert raw atomic occupancy -> soft saturation + blur along X
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> blur_x_occ: array<u32>;
@group(0) @binding(1) var<storage, read_write> blur_x_out: array<vec4<f32>>;

fn read_d0(x: i32, y: u32, z: u32) -> f32 {
    let raw = f32(blur_x_occ[voxel_index(clamp_coord(x), y, z)]) * (1.0 / FIXED_SCALE);
    return 1.0 - exp(-1.6 * raw);
}

@compute @workgroup_size(4, 4, 4)
fn cs_blur_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_N || gid.y >= GRID_N || gid.z >= GRID_N) {
        return;
    }
    let ix = i32(gid.x);
    let r = read_d0(ix, gid.y, gid.z);

    var g = 0.0;
    for (var d: i32 = -3; d <= 3; d = d + 1) {
        g += read_d0(ix + d, gid.y, gid.z) * weight_g(d);
    }

    var b = 0.0;
    for (var d: i32 = -6; d <= 6; d = d + 1) {
        b += read_d0(ix + d, gid.y, gid.z) * weight_b(d);
    }

    var a = 0.0;
    for (var s: i32 = -6; s <= 6; s = s + 1) {
        a += read_d0(ix + s * 2, gid.y, gid.z) * weight_a(s);
    }

    blur_x_out[voxel_index(gid.x, gid.y, gid.z)] = vec4<f32>(r, g, b, a);
}

// ---------------------------------------------------------------------------
// Pass 4: Separable 1D blur along Y
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> blur_y_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> blur_y_out: array<vec4<f32>>;

@compute @workgroup_size(4, 4, 4)
fn cs_blur_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_N || gid.y >= GRID_N || gid.z >= GRID_N) {
        return;
    }
    let iy = i32(gid.y);
    let r = blur_y_in[voxel_index(gid.x, gid.y, gid.z)].x;

    var g = 0.0;
    for (var d: i32 = -3; d <= 3; d = d + 1) {
        g += blur_y_in[voxel_index(gid.x, clamp_coord(iy + d), gid.z)].y * weight_g(d);
    }

    var b = 0.0;
    for (var d: i32 = -6; d <= 6; d = d + 1) {
        b += blur_y_in[voxel_index(gid.x, clamp_coord(iy + d), gid.z)].z * weight_b(d);
    }

    var a = 0.0;
    for (var s: i32 = -6; s <= 6; s = s + 1) {
        a += blur_y_in[voxel_index(gid.x, clamp_coord(iy + s * 2), gid.z)].w * weight_a(s);
    }

    blur_y_out[voxel_index(gid.x, gid.y, gid.z)] = vec4<f32>(r, g, b, a);
}

// ---------------------------------------------------------------------------
// Pass 5: Separable 1D blur along Z -> packed Rgba8Unorm staging buffer
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> blur_z_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> blur_z_out: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn cs_blur_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_N || gid.y >= GRID_N || gid.z >= GRID_N) {
        return;
    }
    let idx = voxel_index(gid.x, gid.y, gid.z);
    if (gid.x == 0u || gid.x == GRID_N - 1u
        || gid.y == 0u || gid.y == GRID_N - 1u
        || gid.z == 0u || gid.z == GRID_N - 1u)
    {
        blur_z_out[idx] = 0u;
        return;
    }

    let iz = i32(gid.z);
    let r = blur_z_in[idx].x;

    var g = 0.0;
    for (var d: i32 = -3; d <= 3; d = d + 1) {
        g += blur_z_in[voxel_index(gid.x, gid.y, clamp_coord(iz + d))].y * weight_g(d);
    }

    var b = 0.0;
    for (var d: i32 = -6; d <= 6; d = d + 1) {
        b += blur_z_in[voxel_index(gid.x, gid.y, clamp_coord(iz + d))].z * weight_b(d);
    }

    var a = 0.0;
    for (var s: i32 = -6; s <= 6; s = s + 1) {
        a += blur_z_in[voxel_index(gid.x, gid.y, clamp_coord(iz + s * 2))].w * weight_a(s);
    }

    blur_z_out[idx] = pack4x8unorm(clamp(vec4<f32>(r, g, b, a), vec4<f32>(0.0), vec4<f32>(1.0)));
}

// ---------------------------------------------------------------------------
// Pass 6: Per-atom 6-pole directional neural MLP -> Valve Ambient Cube
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> eval_gu: GridUniforms;
@group(0) @binding(1) var<uniform> ao_u: CavityAoUniforms;
@group(0) @binding(2) var<storage, read> eval_atoms: array<GpuAtom>;
@group(0) @binding(3) var<storage, read> eval_transforms: array<mat4x4<f32>>;
@group(0) @binding(4) var eval_volume: texture_3d<f32>;
@group(0) @binding(5) var eval_sampler: sampler;
@group(0) @binding(6) var<storage, read_write> eval_out_ao: array<vec4<u32>>;

fn sample_eval_vol(world_pos: vec3<f32>) -> vec4<f32> {
    let uvw = (world_pos - ao_u.grid_origin_voxel.xyz) * ao_u.grid_inv_span_mode.x;
    return textureSampleLevel(eval_volume, eval_sampler, uvw, 0.0);
}

fn eval_mlp_pole(
    v0: vec4<f32>,
    center_world: vec3<f32>,
    n_world: vec3<f32>,
    radius: f32,
    h: f32,
    s_rh: f32,
) -> f32 {
    let hit_world = center_world + n_world * radius;
    let d1 = max(1.15 * radius, 0.85 * h);
    let d2 = max(2.40 * radius, 2.20 * h);
    let d3 = max(5.00 * radius, 5.20 * h);
    let v1 = sample_eval_vol(hit_world + n_world * d1);
    let v2 = sample_eval_vol(hit_world + n_world * d2);
    let v3 = sample_eval_vol(hit_world + n_world * d3);

    let f0 = v0;
    let f1 = v1;
    let f2 = v2;
    let f3 = vec4<f32>(v3.y, v3.z, v3.w, s_rh);
    let slope = ao_u.b3_slope_pad.y;

    var h1: array<vec4<f32>, 8>;
    for (var g = 0u; g < 8u; g = g + 1u) {
        let base = g * 16u;
        let bv = ao_u.b1[g];
        let a0 = dot(ao_u.w1[base + 0u], f0) + dot(ao_u.w1[base + 1u], f1)
            + dot(ao_u.w1[base + 2u], f2) + dot(ao_u.w1[base + 3u], f3) + bv.x;
        let a1 = dot(ao_u.w1[base + 4u], f0) + dot(ao_u.w1[base + 5u], f1)
            + dot(ao_u.w1[base + 6u], f2) + dot(ao_u.w1[base + 7u], f3) + bv.y;
        let a2 = dot(ao_u.w1[base + 8u], f0) + dot(ao_u.w1[base + 9u], f1)
            + dot(ao_u.w1[base + 10u], f2) + dot(ao_u.w1[base + 11u], f3) + bv.z;
        let a3 = dot(ao_u.w1[base + 12u], f0) + dot(ao_u.w1[base + 13u], f1)
            + dot(ao_u.w1[base + 14u], f2) + dot(ao_u.w1[base + 15u], f3) + bv.w;
        let pre = vec4<f32>(a0, a1, a2, a3);
        h1[g] = max(pre, pre * slope);
    }

    var logit = ao_u.b3_slope_pad.x;
    for (var g = 0u; g < 4u; g = g + 1u) {
        let bv = ao_u.b2[g];
        var pre = vec4<f32>(0.0);
        for (var c = 0u; c < 4u; c = c + 1u) {
            let row = (g * 4u + c) * 8u;
            var acc = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                acc += dot(ao_u.w2[row + k], h1[k]);
            }
            if (c == 0u) {
                pre.x = acc + bv.x;
            } else if (c == 1u) {
                pre.y = acc + bv.y;
            } else if (c == 2u) {
                pre.z = acc + bv.z;
            } else {
                pre.w = acc + bv.w;
            }
        }
        let h2g = max(pre, pre * slope);
        logit += dot(ao_u.w3[g], h2g);
    }

    let sig = 1.0 / (1.0 + exp(-clamp(logit, -20.0, 20.0)));
    return mix(ao_u.grid_inv_span_mode.z, ao_u.grid_inv_span_mode.w, sig);
}

fn eval_one_atom(atom_idx: u32) {
    let atom = eval_atoms[atom_idx];
    let r = atom.pos_radius.w;
    let cutaway_active = eval_gu.clip_min.w > 0.5;
    let is_space_fill = eval_gu.counts.w != 0u;
    if (r <= 0.0) {
        let one = pack2x16float(vec2<f32>(1.0, 1.0));
        eval_out_ao[atom_idx] = vec4<u32>(one, one, one, one);
        return;
    }
    // Skip hermetically buried interior atoms in Space-Filling mode unless highlighted or
    // within the 4.0 Å shell behind an active cutaway plane (matches `vs_atom` culling).
    let exempt = (eval_gu.clip_max.w > 0.5) && (atom.flags.y != 0u);
    if (is_space_fill && atom.flags.x == 0u && atom.flags.z != 0u && (exempt || !cutaway_active)) {
        let dark = pack2x16float(vec2<f32>(0.18, 0.18));
        eval_out_ao[atom_idx] = vec4<u32>(dark, dark, dark, dark);
        return;
    }

    var world_pos = atom.pos_radius.xyz;
    if (atom.flags.w != 0xFFFFFFFFu) {
        let part_m = eval_transforms[atom.flags.w];
        world_pos = (part_m * vec4<f32>(world_pos, 1.0)).xyz;
    }
    if (cutaway_active && !exempt) {
        if (world_pos.x < eval_gu.clip_min.x || world_pos.x > eval_gu.clip_max.x
            || world_pos.y < eval_gu.clip_min.y || world_pos.y > eval_gu.clip_max.y
            || world_pos.z < eval_gu.clip_min.z || world_pos.z > eval_gu.clip_max.z)
        {
            let one = pack2x16float(vec2<f32>(1.0, 1.0));
            eval_out_ao[atom_idx] = vec4<u32>(one, one, one, one);
            return;
        }
        if (is_space_fill && atom.flags.x == 0u && atom.flags.z != 0u
            && world_pos.x < eval_gu.clip_max.x - 4.0
            && world_pos.y < eval_gu.clip_max.y - 4.0
            && world_pos.z < eval_gu.clip_max.z - 4.0)
        {
            let dark = pack2x16float(vec2<f32>(0.18, 0.18));
            eval_out_ao[atom_idx] = vec4<u32>(dark, dark, dark, dark);
            return;
        }
    }

    let h = max(ao_u.grid_origin_voxel.w, 0.25);
    let s_rh = clamp(r / h, 0.0, 2.5) * 0.4;
    let v0 = sample_eval_vol(world_pos);

    let px = eval_mlp_pole(v0, world_pos, vec3<f32>( 1.0,  0.0,  0.0), r, h, s_rh);
    let nx = eval_mlp_pole(v0, world_pos, vec3<f32>(-1.0,  0.0,  0.0), r, h, s_rh);
    let py = eval_mlp_pole(v0, world_pos, vec3<f32>( 0.0,  1.0,  0.0), r, h, s_rh);
    let ny = eval_mlp_pole(v0, world_pos, vec3<f32>( 0.0, -1.0,  0.0), r, h, s_rh);
    let pz = eval_mlp_pole(v0, world_pos, vec3<f32>( 0.0,  0.0,  1.0), r, h, s_rh);
    let nz = eval_mlp_pole(v0, world_pos, vec3<f32>( 0.0,  0.0, -1.0), r, h, s_rh);
    let mean_ao = (px + nx + py + ny + pz + nz) * (1.0 / 6.0);

    eval_out_ao[atom_idx] = vec4<u32>(
        pack2x16float(vec2<f32>(px, nx)),
        pack2x16float(vec2<f32>(py, ny)),
        pack2x16float(vec2<f32>(pz, nz)),
        pack2x16float(vec2<f32>(mean_ao, 1.0)),
    );
}

@compute @workgroup_size(64)
fn cs_eval_atom_ao(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let primary = eval_gu.counts.x;
    let fluid_count = eval_gu.counts.z;
    if (idx < primary) {
        eval_one_atom(idx);
    } else if (idx < primary + fluid_count) {
        eval_one_atom(eval_gu.counts.y + (idx - primary));
    }
}

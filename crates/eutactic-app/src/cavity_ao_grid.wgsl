// Live multi-scale 64^3 3D atom-occupancy volume builder for Neural Multi-Bounce Cavity AO.
// Runs in 100% Core WebGPU WGSL (zero extensions, <= 3 storage buffers per pass, wasm32-clean).
//
// Pass 1 (`cs_clear_grid`):  zeroes the 64^3 atomic fixed-point occupancy grid.
// Pass 2 (`cs_splat_atoms`): reads live `atoms` + `part_transforms`, respects active cutaways,
//                            and trilinearly splats physical volume fraction `(4/3 pi r^3)/h^3`.
// Pass 3 (`cs_blur_x`):      converts raw occupancy to smooth saturation `1 - exp(-1.6*occ)`
//                            and computes 4-scale 1D Gaussian blurs along X into `buf_x`.
// Pass 4 (`cs_blur_y`):      separable 1D Gaussian blurs along Y into `buf_y`.
// Pass 5 (`cs_blur_z`):      separable 1D Gaussian blurs along Z, zeroes outer boundary shell
//                            (guaranteeing exact ClampToEdge=0 outside), and writes `Rgba8Unorm` 3D texture.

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
    // x = primary atom count, y = fluid_tail_offset, z = fluid_site_count, w = unused
    counts: vec4<u32>,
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
    // Physical fractional sphere volume in voxel units: (4/3 * pi * r^3) / h^3.
    let rh = r * inv_h;
    let mass = min(4.1887903 * rh * rh * rh, 12.0);
    if (mass <= 1e-6) {
        return;
    }

    // Cell-center coordinate: voxel i sits at center (i + 0.5) * h.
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
//   Scale G (small):  radius 3 (7 taps,  sigma = 1.5 voxels)
//   Scale B (medium): radius 6 (13 taps, sigma = 3.2 voxels)
//   Scale A (wide):   radius 12 step 2 (13 taps, sigma = 6.0 voxels)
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
    // Taps at offsets 0, ±2, ±4, ±6, ±8, ±10, ±12 (sigma = 6.0 voxels, normalized sum = 1.0).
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
// Pass 5: Separable 1D blur along Z + write 64^3 Rgba8Unorm 3D texture
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<storage, read> blur_z_in: array<vec4<f32>>;
@group(0) @binding(1) var ao_volume_out: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_blur_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID_N || gid.y >= GRID_N || gid.z >= GRID_N) {
        return;
    }
    // Zero outer 1-voxel border shell so hardware ClampToEdge sampling outside the
    // bounding cube always returns exact 0.0 (open empty space).
    if (gid.x == 0u || gid.x == GRID_N - 1u
        || gid.y == 0u || gid.y == GRID_N - 1u
        || gid.z == 0u || gid.z == GRID_N - 1u)
    {
        textureStore(ao_volume_out, vec3<i32>(gid), vec4<f32>(0.0));
        return;
    }

    let iz = i32(gid.z);
    let r = blur_z_in[voxel_index(gid.x, gid.y, gid.z)].x;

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

    textureStore(
        ao_volume_out,
        vec3<i32>(gid),
        clamp(vec4<f32>(r, g, b, a), vec4<f32>(0.0), vec4<f32>(1.0)),
    );
}

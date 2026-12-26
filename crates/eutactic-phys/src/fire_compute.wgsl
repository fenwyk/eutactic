// Zero-scatter CSR bonded + cell-list shifted-force LJ 12-6 + FIRE integrator in WGSL (wgpu 31).

struct SimUniforms {
    // x = atom_count, y = grid_nx, z = grid_ny, w = grid_nz
    counts: vec4<u32>,
    // xyz = grid_min (Å), w = inv_cell_size (1 / Å)
    grid_origin: vec4<f32>,
    // x = lj_cutoff (Å), y = dt, z = alpha, w = max_disp (Å)
    sim_params: vec4<f32>,
    // x = fire_mix (alpha * |v| / |f|), y = reset_vel (1.0 = zero vel), z = unused, w = unused
    fire_params: vec4<f32>,
    // Base offsets into `index_pool`:
    // x = bond_offsets, y = angle_offsets, z = excl_offsets, w = excl_entries
    pool_bases_a: vec4<u32>,
    // x = cell_offsets, y = cell_atoms, z = unused, w = unused
    pool_bases_b: vec4<u32>,
}

struct GpuCsrBond {
    other: u32,
    r0: f32,
    k: f32,
    _pad: u32,
}

struct GpuCsrAngle {
    i: u32,
    j: u32,
    k: u32,
    role: u32,       // 0 = end i, 1 = vertex j, 2 = end k
    cos_theta0: f32,
    k_ev: f32,
    _pad0: u32,
    _pad1: u32,
}

// Packed into 8 storage buffers (<= WebGPU default max_storage_buffers_per_shader_stage = 8).
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4<f32>>;
// xyz = force (eV/Å), w = signed per-atom potential energy (eV)
@group(0) @binding(3) var<storage, read_write> forces_strain: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> atom_params: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bond_entries: array<GpuCsrBond>;
@group(0) @binding(6) var<storage, read> angle_entries: array<GpuCsrAngle>;
// Contiguous u32 pool: [bond_offsets | angle_offsets | excl_offsets | excl_entries | cell_offsets | cell_atoms]
@group(0) @binding(7) var<storage, read> index_pool: array<u32>;
// Per-workgroup FIRE reduction scratch: 2 vec4<f32> per 128-atom workgroup
// [wg*2 + 0] = (sum_power, sum_v2, sum_f2, max_f), [wg*2 + 1] = (sum_energy, mobile_count, 0, 0)
@group(0) @binding(8) var<storage, read_write> reduce_out: array<vec4<f32>>;

fn is_excluded(i: u32, j: u32) -> bool {
    let eo_base = u.pool_bases_a.z;
    let ee_base = u.pool_bases_a.w;
    let start = index_pool[eo_base + i];
    let end = index_pool[eo_base + i + 1u];
    for (var idx = start; idx < end; idx = idx + 1u) {
        if (index_pool[ee_base + idx] == j) {
            return true;
        }
    }
    return false;
}

fn shifted_force_lj(r: f32, sigma: f32, eps: f32, rc: f32) -> vec2<f32> {
    let sc2 = (sigma / rc) * (sigma / rc);
    let sc6 = sc2 * sc2 * sc2;
    let sc12 = sc6 * sc6;
    let u_c = 4.0 * eps * (sc12 - sc6);
    let du_c = (24.0 * eps / rc) * (sc6 - 2.0 * sc12);

    let r_floor = 0.55 * sigma;
    if (r >= r_floor) {
        let s2 = (sigma / r) * (sigma / r);
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let u_val = 4.0 * eps * (s12 - s6);
        let du_val = (24.0 * eps / r) * (s6 - 2.0 * s12);
        return vec2<f32>(u_val - u_c - (r - rc) * du_c, du_val - du_c);
    } else {
        let s2 = (sigma / r_floor) * (sigma / r_floor);
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let u_f = 4.0 * eps * (s12 - s6) - u_c - (r_floor - rc) * du_c;
        let du_f = (24.0 * eps / r_floor) * (s6 - 2.0 * s12) - du_c;
        return vec2<f32>(u_f + (r - r_floor) * du_f, du_f);
    }
}

@compute @workgroup_size(128)
fn compute_forces(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 128u) + gid.x;
    let n = u.counts.x;
    if (i >= n) {
        return;
    }

    let pi = positions[i].xyz;
    let ap = atom_params[i];
    let sig_i = ap.x;
    let eps_i = ap.y;
    let is_frozen = ap.w > 0.5;

    var f_tot = vec3<f32>(0.0);
    var strain_i = 0.0;

    // 1. Harmonic covalent bond stretches (zero-scatter CSR)
    let bo_base = u.pool_bases_a.x;
    let b_start = index_pool[bo_base + i];
    let b_end = index_pool[bo_base + i + 1u];
    for (var bi = b_start; bi < b_end; bi = bi + 1u) {
        let b = bond_entries[bi];
        let pj = positions[b.other].xyz;
        let d = pj - pi;
        let r = max(length(d), 1e-6);
        let dr = r - b.r0;
        strain_i += 0.25 * b.k * dr * dr;
        f_tot += (d / r) * (b.k * dr);
    }

    // 2. Singularity-free cosine angle bends (zero-scatter CSR)
    let ao_base = u.pool_bases_a.y;
    let a_start = index_pool[ao_base + i];
    let a_end = index_pool[ao_base + i + 1u];
    for (var ai = a_start; ai < a_end; ai = ai + 1u) {
        let ang = angle_entries[ai];
        let p_i = positions[ang.i].xyz;
        let p_j = positions[ang.j].xyz;
        let p_k = positions[ang.k].xyz;
        let u_vec = p_i - p_j;
        let v_vec = p_k - p_j;
        let ru = max(length(u_vec), 1e-6);
        let rv = max(length(v_vec), 1e-6);
        let uh = u_vec / ru;
        let vh = v_vec / rv;
        let cos_t = clamp(dot(uh, vh), -1.0, 1.0);
        let dc = cos_t - ang.cos_theta0;
        let e_ang = 0.5 * ang.k_ev * dc * dc;
        let coeff = -ang.k_ev * dc;
        let fi = ((vh - uh * cos_t) / ru) * coeff;
        let fk = ((uh - vh * cos_t) / rv) * coeff;

        if (ang.role == 0u) {
            f_tot += fi;
            strain_i += 0.25 * e_ang;
        } else if (ang.role == 1u) {
            f_tot -= (fi + fk);
            strain_i += 0.5 * e_ang;
        } else {
            f_tot += fk;
            strain_i += 0.25 * e_ang;
        }
    }

    // 3. Uniform spatial-grid shifted-force Lennard-Jones 12-6
    let nx = i32(u.counts.y);
    let ny = i32(u.counts.z);
    let nz = i32(u.counts.w);
    let rc = u.sim_params.x;
    let rc2 = rc * rc;
    let rel = (pi - u.grid_origin.xyz) * u.grid_origin.w;
    let cx = clamp(i32(floor(rel.x)), 0, nx - 1);
    let cy = clamp(i32(floor(rel.y)), 0, ny - 1);
    let cz = clamp(i32(floor(rel.z)), 0, nz - 1);

    for (var dx = -1; dx <= 1; dx = dx + 1) {
        let gx = cx + dx;
        if (gx < 0 || gx >= nx) {
            continue;
        }
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = cy + dy;
            if (gy < 0 || gy >= ny) {
                continue;
            }
            for (var dz = -1; dz <= 1; dz = dz + 1) {
                let gz = cz + dz;
                if (gz < 0 || gz >= nz) {
                    continue;
                }
                let cell_idx = u32((gx * ny + gy) * nz + gz);
                let co_base = u.pool_bases_b.x;
                let ca_base = u.pool_bases_b.y;
                let c_start = index_pool[co_base + cell_idx];
                let c_end = index_pool[co_base + cell_idx + 1u];
                for (var ci = c_start; ci < c_end; ci = ci + 1u) {
                    let j = index_pool[ca_base + ci];
                    if (j == i || is_excluded(i, j)) {
                        continue;
                    }
                    let pj = positions[j].xyz;
                    let d = pj - pi;
                    let r2 = dot(d, d);
                    if (r2 >= rc2 || r2 < 1e-10) {
                        continue;
                    }
                    let r = sqrt(r2);
                    let ap_j = atom_params[j];
                    let sigma = 0.5 * (sig_i + ap_j.x);
                    let eps = sqrt(eps_i * ap_j.y);
                    let lj = shifted_force_lj(r, sigma, eps, rc);
                    f_tot += (d / r) * lj.y;
                    strain_i += 0.5 * lj.x;
                }
            }
        }
    }

    if (is_frozen) {
        forces_strain[i] = vec4<f32>(0.0, 0.0, 0.0, strain_i);
    } else {
        forces_strain[i] = vec4<f32>(f_tot.x, f_tot.y, f_tot.z, strain_i);
    }
}

@compute @workgroup_size(128)
fn fire_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 128u) + gid.x;
    if (i >= u.counts.x) {
        return;
    }
    let ap = atom_params[i];
    let inv_m = ap.z;
    if (inv_m <= 0.0 || ap.w > 0.5) {
        velocities[i] = vec4<f32>(0.0);
        return;
    }

    let dt = u.sim_params.y;
    let alpha = u.sim_params.z;
    let max_disp = u.sim_params.w;
    let fire_mix = u.fire_params.x;
    let reset_vel = u.fire_params.y > 0.5;

    let f = forces_strain[i].xyz;
    var v = velocities[i].xyz;
    if (reset_vel) {
        v = vec3<f32>(0.0);
    } else {
        v = v * (1.0 - alpha) + f * fire_mix;
    }
    v += f * (dt * inv_m);

    var disp = v * dt;
    let dlen = length(disp);
    if (dlen > max_disp && dlen > 1e-8) {
        let scale = max_disp / dlen;
        disp *= scale;
        v *= scale;
    }

    let p_old = positions[i];
    positions[i] = vec4<f32>(p_old.xyz + disp, p_old.w);
    velocities[i] = vec4<f32>(v, 0.0);
}

var<workgroup> smem_a: array<vec4<f32>, 128>;
var<workgroup> smem_b: array<vec4<f32>, 128>;

@compute @workgroup_size(128)
fn fire_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 128u) + gid.x;
    let lane = lid.x;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    if (i < u.counts.x) {
        let ap = atom_params[i];
        let fs = forces_strain[i];
        b.x = fs.w;
        if (ap.z > 0.0 && ap.w <= 0.5) {
            let f = fs.xyz;
            let v = velocities[i].xyz;
            let f2 = dot(f, f);
            let v2 = dot(v, v);
            let p = dot(f, v);
            let fmag = sqrt(f2);
            a = vec4<f32>(p, v2, f2, fmag);
            b.y = 1.0;
        }
    }
    smem_a[lane] = a;
    smem_b[lane] = b;
    workgroupBarrier();

    var stride = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let oa = smem_a[lane + stride];
            let ca = smem_a[lane];
            smem_a[lane] = vec4<f32>(ca.x + oa.x, ca.y + oa.y, ca.z + oa.z, max(ca.w, oa.w));
            smem_b[lane] = smem_b[lane] + smem_b[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lane == 0u) {
        let wg_idx = wid.y * nwg.x + wid.x;
        reduce_out[wg_idx * 2u] = smem_a[0];
        reduce_out[wg_idx * 2u + 1u] = smem_b[0];
    }
}

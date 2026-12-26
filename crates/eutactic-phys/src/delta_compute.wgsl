// Two-scale conservative E(3)-equivariant Cartesian ACE-MLP + inter-part pair Δ-potential
// compute shader for `eutactic-phys` (`wgpu 31`, WebGPU default <= 8 storage buffers/stage).
//
// Zero-scatter two-pass adjoint architecture (no float atomics, exact Newton's 3rd law):
//   1. `delta_ace_forward`: gathers neighbors in scope, computes L=0,1,2 density projections,
//      runs the 2-layer `tanh` species MLP forward + analytical backprop, accumulates per-atom
//      energy into `forces_strain[i].w`, and writes compact per-atom adjoint tensors
//      `(dE_i/dA0, dE_i/dA1, dE_i/dA2)` to `adj_scratch[i]`.
//   2. `delta_ace_gather`: for each mobile atom `i`, gathers both `-dE_i/dr_i` (using
//      `adj_scratch[i]`) and `-dE_j/dr_i` (using `adj_scratch[j]`) in a single neighbor pass,
//      halving RBF `exp()` evaluations via exact L=0/1/2 parity reduction.
//   3. `delta_inter_pair`: gathers cross-part (`part_j != part_i`) Gaussian-RBF pair residual
//      energy (`0.5 * E_pair` per endpoint) and conservative force directly into `forces_strain[i]`.

const MAX_SB1: u32 = 48u;
const MAX_SB2: u32 = 48u;
const MAX_DESC: u32 = 384u;
const MAX_HIDDEN: u32 = 128u;
const ONE_THIRD: f32 = 0.3333333432674408;

struct DeltaUniforms {
    // [n_atoms, s_ace, b0, b1]
    dims_a: vec4<u32>,
    // [b2, desc_dim, hidden_dim, scope_mode]
    // scope_mode: 0 = All, 1 = IntraPart (part_j == part_i), 2 = InterPartZeroAnchored (part_j != part_i)
    dims_b: vec4<u32>,
    // [s_pair, k_pair, adj_stride, mlp_stride]
    dims_c: vec4<u32>,
    // [ace_nx, ace_ny, ace_nz, ace_cell_off_base]
    ace_grid: vec4<u32>,
    // [ace_cell_atm_base, pair_nx, pair_ny, pair_nz]
    pair_grid: vec4<u32>,
    // [pair_cell_off_base, pair_cell_atm_base, 0, 0]
    cell_bases: vec4<u32>,
    // [rbf0_base, rbf1_base, rbf2_base, mlp_base]
    w_bases_a: vec4<u32>,
    // [e_zero_base, pair_rbf_base, pair_w_base, 0]
    w_bases_b: vec4<u32>,
    // [ace_origin.x, ace_origin.y, ace_origin.z, ace_inv_cell]
    ace_origin: vec4<f32>,
    // [pair_origin.x, pair_origin.y, pair_origin.z, pair_inv_cell]
    pair_origin: vec4<f32>,
    // [ace_rcut, inv_sig0_2, inv_sig1_2, inv_sig2_2]
    ace_params: vec4<f32>,
    // [pair_rcut, pair_inv_sig2, 0.0, 0.0]
    pair_params: vec4<f32>,
}

struct SymMat3 {
    xx: f32,
    yy: f32,
    zz: f32,
    xy: f32,
    xz: f32,
    yz: f32,
}

@group(0) @binding(0) var<uniform> u: DeltaUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> forces_strain: array<vec4<f32>>;
// x = ace_species_id, y = pair_species_id, z = part_id, w = flags (bit 0 = frozen)
@group(0) @binding(3) var<storage, read> atom_meta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> cell_pool: array<u32>;
@group(0) @binding(5) var<storage, read> weights_pool: array<f32>;
@group(0) @binding(6) var<storage, read_write> adj_scratch: array<f32>;

fn sym_zero() -> SymMat3 {
    return SymMat3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn sym_frob_dot(a: SymMat3, b: SymMat3) -> f32 {
    return a.xx * b.xx + a.yy * b.yy + a.zz * b.zz
        + 2.0 * (a.xy * b.xy + a.xz * b.xz + a.yz * b.yz);
}

fn sym_mul_vec(m: SymMat3, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        m.xx * v.x + m.xy * v.y + m.xz * v.z,
        m.xy * v.x + m.yy * v.y + m.yz * v.z,
        m.xz * v.x + m.yz * v.y + m.zz * v.z,
    );
}

fn sym_add_scaled(dst: SymMat3, src: SymMat3, s: f32) -> SymMat3 {
    return SymMat3(
        dst.xx + src.xx * s,
        dst.yy + src.yy * s,
        dst.zz + src.zz * s,
        dst.xy + src.xy * s,
        dst.xz + src.xz * s,
        dst.yz + src.yz * s,
    );
}

fn safe_tanh(x: f32) -> f32 {
    // Prevents `exp(2x)` overflow to `Inf/Inf = NaN` on GPUs that expand `tanh` in `f32`;
    // `tanh(15.0)` is already exact `1.0_f32` to all 24 mantissa bits.
    return tanh(clamp(x, -15.0, 15.0));
}

fn quintic_cutoff(r: f32, r_cut: f32) -> vec2<f32> {
    if (r >= r_cut || r_cut <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let x = r / r_cut;
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x3 * x;
    let x5 = x4 * x;
    let fc = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x5;
    let omx = 1.0 - x;
    let dfc_dr = -30.0 * x2 * omx * omx / r_cut;
    return vec2<f32>(fc, dfc_dr);
}

fn gaussian_rbf(r: f32, mu: f32, inv_sigma2: f32, fc: f32, dfc_dr: f32) -> vec2<f32> {
    let diff = r - mu;
    let g = exp(-diff * diff * inv_sigma2);
    let dg_dr = g * (-2.0 * diff * inv_sigma2);
    return vec2<f32>(g * fc, dg_dr * fc + g * dfc_dr);
}

fn unordered_pair_idx(sa: u32, sb: u32, s: u32) -> u32 {
    let lo = min(sa, sb);
    let hi = max(sa, sb);
    if (lo == 0u) {
        return hi;
    }
    return lo * s - (lo * (lo - 1u)) / 2u + (hi - lo);
}

fn scope_matches(scope_mode: u32, part_i: u32, part_j: u32) -> bool {
    if (scope_mode == 1u) {
        return part_j == part_i;
    }
    if (scope_mode == 2u) {
        return part_j != part_i;
    }
    return true;
}

@compute @workgroup_size(64)
fn delta_ace_forward(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let n_atoms = u.dims_a.x;
    if (i >= n_atoms) {
        return;
    }

    let s = u.dims_a.y;
    let b0 = u.dims_a.z;
    let b1 = u.dims_a.w;
    let b2 = u.dims_b.x;
    let d = u.dims_b.y;
    let h = u.dims_b.z;
    let scope_mode = u.dims_b.w;
    let adj_stride = u.dims_c.z;
    let mlp_stride = u.dims_c.w;

    let pi = positions[i].xyz;
    let meta_i = atom_meta[i];
    let si = meta_i.x;
    let part_i = meta_i.z;

    let r_cut = u.ace_params.x;
    let r_cut2 = r_cut * r_cut;
    let inv_sig0_2 = u.ace_params.y;
    let inv_sig1_2 = u.ace_params.z;
    let inv_sig2_2 = u.ace_params.w;

    let rbf0_base = u.w_bases_a.x;
    let rbf1_base = u.w_bases_a.y;
    let rbf2_base = u.w_bases_a.z;
    let mlp_base = u.w_bases_a.w;

    var desc: array<f32, MAX_DESC>;
    var a1: array<vec3<f32>, MAX_SB1>;
    var a2: array<SymMat3, MAX_SB2>;
    var h1: array<f32, MAX_HIDDEN>;
    var dh1: array<f32, MAX_HIDDEN>;

    for (var k = 0u; k < d; k = k + 1u) {
        desc[k] = 0.0;
    }
    let sb1 = s * b1;
    for (var k = 0u; k < sb1; k = k + 1u) {
        a1[k] = vec3<f32>(0.0);
    }
    let sb2 = s * b2;
    for (var k = 0u; k < sb2; k = k + 1u) {
        a2[k] = sym_zero();
    }

    let nx = i32(u.ace_grid.x);
    let ny = i32(u.ace_grid.y);
    let nz = i32(u.ace_grid.z);
    let cell_off_base = u.ace_grid.w;
    let cell_atm_base = u.pair_grid.x;

    let rel = (pi - u.ace_origin.xyz) * u.ace_origin.w;
    let cx = clamp(i32(floor(rel.x)), 0, nx - 1);
    let cy = clamp(i32(floor(rel.y)), 0, ny - 1);
    let cz = clamp(i32(floor(rel.z)), 0, nz - 1);

    var nbr_count = 0u;

    for (var dx = -1; dx <= 1; dx = dx + 1) {
        let gx = cx + dx;
        if (gx < 0 || gx >= nx) { continue; }
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = cy + dy;
            if (gy < 0 || gy >= ny) { continue; }
            for (var dz = -1; dz <= 1; dz = dz + 1) {
                let gz = cz + dz;
                if (gz < 0 || gz >= nz) { continue; }
                let cid = u32((gx * ny + gy) * nz + gz);
                let c_start = cell_pool[cell_off_base + cid];
                let c_end = cell_pool[cell_off_base + cid + 1u];
                for (var ptr = c_start; ptr < c_end; ptr = ptr + 1u) {
                    let j = cell_pool[cell_atm_base + ptr];
                    if (j == i) { continue; }
                    let meta_j = atom_meta[j];
                    if (!scope_matches(scope_mode, part_i, meta_j.z)) {
                        continue;
                    }
                    let delta = positions[j].xyz - pi;
                    let r2 = dot(delta, delta);
                    if (r2 <= 1e-12 || r2 >= r_cut2) {
                        continue;
                    }
                    let r = sqrt(r2);
                    let u_dir = delta / r;
                    let cut = quintic_cutoff(r, r_cut);
                    let fc = cut.x;
                    let dfc_dr = cut.y;
                    let sj = meta_j.x;
                    nbr_count = nbr_count + 1u;

                    let off0 = sj * b0;
                    for (var b = 0u; b < b0; b = b + 1u) {
                        let mu = weights_pool[rbf0_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                        desc[off0 + b] = desc[off0 + b] + rbf.x;
                    }
                    let off1 = sj * b1;
                    for (var b = 0u; b < b1; b = b + 1u) {
                        let mu = weights_pool[rbf1_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                        a1[off1 + b] = a1[off1 + b] + u_dir * rbf.x;
                    }
                    let off2 = sj * b2;
                    for (var b = 0u; b < b2; b = b + 1u) {
                        let mu = weights_pool[rbf2_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                        let w = rbf.x;
                        var m = a2[off2 + b];
                        m.xx = m.xx + w * (u_dir.x * u_dir.x - ONE_THIRD);
                        m.yy = m.yy + w * (u_dir.y * u_dir.y - ONE_THIRD);
                        m.zz = m.zz + w * (u_dir.z * u_dir.z - ONE_THIRD);
                        m.xy = m.xy + w * (u_dir.x * u_dir.y);
                        m.xz = m.xz + w * (u_dir.x * u_dir.z);
                        m.yz = m.yz + w * (u_dir.y * u_dir.z);
                        a2[off2 + b] = m;
                    }
                }
            }
        }
    }

    let adj_base = i * adj_stride;

    // Fast skip for zero-anchored inter-part atoms with no cross-part neighbors.
    if (scope_mode == 2u && nbr_count == 0u) {
        for (var k = 0u; k < adj_stride; k = k + 1u) {
            adj_scratch[adj_base + k] = 0.0;
        }
        return;
    }

    // Assemble rotationally invariant L=1 and L=2 descriptor slots.
    let p_count = (s * (s + 1u)) / 2u;
    let offset1 = s * b0;
    let offset2 = offset1 + p_count * b1;
    var p_idx = 0u;
    for (var sa = 0u; sa < s; sa = sa + 1u) {
        for (var sb = sa; sb < s; sb = sb + 1u) {
            for (var b = 0u; b < b1; b = b + 1u) {
                desc[offset1 + p_idx * b1 + b] = dot(a1[sa * b1 + b], a1[sb * b1 + b]);
            }
            for (var b = 0u; b < b2; b = b + 1u) {
                desc[offset2 + p_idx * b2 + b] = sym_frob_dot(a2[sa * b2 + b], a2[sb * b2 + b]);
            }
            p_idx = p_idx + 1u;
        }
    }

    // Species MLP weight offsets inside `weights_pool`.
    let sp_base = mlp_base + si * mlp_stride;
    let mean_off = sp_base;
    let inv_std_off = mean_off + d;
    let w1_off = inv_std_off + d;
    let b1_off = w1_off + h * d;
    let w2_off = b1_off + h;
    let b2_off = w2_off + h * h;
    let wout_off = b2_off + h;
    let bout_off = wout_off + h;

    // Standardize descriptor in-place.
    for (var k = 0u; k < d; k = k + 1u) {
        desc[k] = (desc[k] - weights_pool[mean_off + k]) * weights_pool[inv_std_off + k];
    }

    // Hidden layer 1: `h1 = tanh(W1 * x_norm + b1)`.
    for (var r_idx = 0u; r_idx < h; r_idx = r_idx + 1u) {
        var acc = weights_pool[b1_off + r_idx];
        let row = w1_off + r_idx * d;
        for (var k = 0u; k < d; k = k + 1u) {
            acc = acc + weights_pool[row + k] * desc[k];
        }
        h1[r_idx] = safe_tanh(acc);
    }

    // Hidden layer 2 + fused backprop into `dh1` (avoids storing an `h2` array).
    for (var c_idx = 0u; c_idx < h; c_idx = c_idx + 1u) {
        dh1[c_idx] = 0.0;
    }
    var energy_i = weights_pool[bout_off];
    for (var r_idx = 0u; r_idx < h; r_idx = r_idx + 1u) {
        var acc = weights_pool[b2_off + r_idx];
        let row = w2_off + r_idx * h;
        for (var c_idx = 0u; c_idx < h; c_idx = c_idx + 1u) {
            acc = acc + weights_pool[row + c_idx] * h1[c_idx];
        }
        let act2 = safe_tanh(acc);
        let wo = weights_pool[wout_off + r_idx];
        energy_i = energy_i + wo * act2;
        let delta2 = wo * (1.0 - act2 * act2);
        for (var c_idx = 0u; c_idx < h; c_idx = c_idx + 1u) {
            dh1[c_idx] = dh1[c_idx] + delta2 * weights_pool[row + c_idx];
        }
    }

    if (scope_mode == 2u) {
        energy_i = energy_i - weights_pool[u.w_bases_b.x + si];
    }
    let prev_fs = forces_strain[i];
    forces_strain[i] = vec4<f32>(prev_fs.xyz, prev_fs.w + energy_i);

    // Backprop through Layer 1 and standardization into `desc` (now holding `grad_desc`).
    for (var c_idx = 0u; c_idx < h; c_idx = c_idx + 1u) {
        let act1 = h1[c_idx];
        dh1[c_idx] = dh1[c_idx] * (1.0 - act1 * act1);
    }
    for (var k = 0u; k < d; k = k + 1u) {
        desc[k] = 0.0;
    }
    for (var r_idx = 0u; r_idx < h; r_idx = r_idx + 1u) {
        let d1 = dh1[r_idx];
        let row = w1_off + r_idx * d;
        for (var k = 0u; k < d; k = k + 1u) {
            desc[k] = desc[k] + d1 * weights_pool[row + k];
        }
    }
    for (var k = 0u; k < d; k = k + 1u) {
        desc[k] = desc[k] * weights_pool[inv_std_off + k];
    }

    // Store per-atom adjoint tensors into `adj_scratch[adj_base ..]`:
    //   [0 .. s*b0)                        : dE_i / dA0[sj, b]
    //   [s*b0 .. s*b0 + s*b1*3)            : dE_i / dA1[sj, b] (vec3)
    //   [s*b0 + s*b1*3 .. adj_stride)      : dE_i / dA2[sj, b] (SymMat3)
    let sb0 = s * b0;
    for (var idx = 0u; idx < sb0; idx = idx + 1u) {
        adj_scratch[adj_base + idx] = desc[idx];
    }

    let adj_a1_off = adj_base + sb0;
    let adj_a2_off = adj_a1_off + sb1 * 3u;

    for (var sj = 0u; sj < s; sj = sj + 1u) {
        for (var b = 0u; b < b1; b = b + 1u) {
            var v_eff = vec3<f32>(0.0);
            var pid = 0u;
            for (var sa = 0u; sa < s; sa = sa + 1u) {
                for (var sb = sa; sb < s; sb = sb + 1u) {
                    let g = desc[offset1 + pid * b1 + b];
                    if (g != 0.0) {
                        if (sa == sj && sb == sj) {
                            v_eff = v_eff + a1[sj * b1 + b] * (2.0 * g);
                        } else if (sa == sj) {
                            v_eff = v_eff + a1[sb * b1 + b] * g;
                        } else if (sb == sj) {
                            v_eff = v_eff + a1[sa * b1 + b] * g;
                        }
                    }
                    pid = pid + 1u;
                }
            }
            let out_idx = adj_a1_off + (sj * b1 + b) * 3u;
            adj_scratch[out_idx] = v_eff.x;
            adj_scratch[out_idx + 1u] = v_eff.y;
            adj_scratch[out_idx + 2u] = v_eff.z;
        }

        for (var b = 0u; b < b2; b = b + 1u) {
            var m_eff = sym_zero();
            var pid = 0u;
            for (var sa = 0u; sa < s; sa = sa + 1u) {
                for (var sb = sa; sb < s; sb = sb + 1u) {
                    let g = desc[offset2 + pid * b2 + b];
                    if (g != 0.0) {
                        if (sa == sj && sb == sj) {
                            m_eff = sym_add_scaled(m_eff, a2[sj * b2 + b], 2.0 * g);
                        } else if (sa == sj) {
                            m_eff = sym_add_scaled(m_eff, a2[sb * b2 + b], g);
                        } else if (sb == sj) {
                            m_eff = sym_add_scaled(m_eff, a2[sa * b2 + b], g);
                        }
                    }
                    pid = pid + 1u;
                }
            }
            let out_idx = adj_a2_off + (sj * b2 + b) * 6u;
            adj_scratch[out_idx] = m_eff.xx;
            adj_scratch[out_idx + 1u] = m_eff.yy;
            adj_scratch[out_idx + 2u] = m_eff.zz;
            adj_scratch[out_idx + 3u] = m_eff.xy;
            adj_scratch[out_idx + 4u] = m_eff.xz;
            adj_scratch[out_idx + 5u] = m_eff.yz;
        }
    }
}

@compute @workgroup_size(64)
fn delta_ace_gather(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let n_atoms = u.dims_a.x;
    if (i >= n_atoms) {
        return;
    }

    let meta_i = atom_meta[i];
    if ((meta_i.w & 1u) != 0u) {
        forces_strain[i] = vec4<f32>(0.0, 0.0, 0.0, forces_strain[i].w);
        return;
    }

    let s = u.dims_a.y;
    let b0 = u.dims_a.z;
    let b1 = u.dims_a.w;
    let b2 = u.dims_b.x;
    let scope_mode = u.dims_b.w;
    let adj_stride = u.dims_c.z;

    let sb0 = s * b0;
    let sb1 = s * b1;
    let adj_i_base = i * adj_stride;

    let pi = positions[i].xyz;
    let si = meta_i.x;
    let part_i = meta_i.z;

    let r_cut = u.ace_params.x;
    let r_cut2 = r_cut * r_cut;
    let inv_sig0_2 = u.ace_params.y;
    let inv_sig1_2 = u.ace_params.z;
    let inv_sig2_2 = u.ace_params.w;

    let rbf0_base = u.w_bases_a.x;
    let rbf1_base = u.w_bases_a.y;
    let rbf2_base = u.w_bases_a.z;

    let nx = i32(u.ace_grid.x);
    let ny = i32(u.ace_grid.y);
    let nz = i32(u.ace_grid.z);
    let cell_off_base = u.ace_grid.w;
    let cell_atm_base = u.pair_grid.x;

    let rel = (pi - u.ace_origin.xyz) * u.ace_origin.w;
    let cx = clamp(i32(floor(rel.x)), 0, nx - 1);
    let cy = clamp(i32(floor(rel.y)), 0, ny - 1);
    let cz = clamp(i32(floor(rel.z)), 0, nz - 1);

    var force_i = vec3<f32>(0.0);

    for (var dx = -1; dx <= 1; dx = dx + 1) {
        let gx = cx + dx;
        if (gx < 0 || gx >= nx) { continue; }
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = cy + dy;
            if (gy < 0 || gy >= ny) { continue; }
            for (var dz = -1; dz <= 1; dz = dz + 1) {
                let gz = cz + dz;
                if (gz < 0 || gz >= nz) { continue; }
                let cid = u32((gx * ny + gy) * nz + gz);
                let c_start = cell_pool[cell_off_base + cid];
                let c_end = cell_pool[cell_off_base + cid + 1u];
                for (var ptr = c_start; ptr < c_end; ptr = ptr + 1u) {
                    let j = cell_pool[cell_atm_base + ptr];
                    if (j == i) { continue; }
                    let meta_j = atom_meta[j];
                    if (!scope_matches(scope_mode, part_i, meta_j.z)) {
                        continue;
                    }
                    let delta = positions[j].xyz - pi;
                    let r2 = dot(delta, delta);
                    if (r2 <= 1e-12 || r2 >= r_cut2) {
                        continue;
                    }
                    let r = sqrt(r2);
                    let inv_r = 1.0 / r;
                    let u_dir = delta * inv_r;
                    let cut = quintic_cutoff(r, r_cut);
                    let fc = cut.x;
                    let dfc_dr = cut.y;
                    let sj = meta_j.x;
                    let adj_j_base = j * adj_stride;

                    // L = 0 radial: odd in `u`, so both `i <- i` and `i <- j` add with `+`.
                    let i_a0 = adj_i_base + sj * b0;
                    let j_a0 = adj_j_base + si * b0;
                    for (var b = 0u; b < b0; b = b + 1u) {
                        let g_sum = adj_scratch[i_a0 + b] + adj_scratch[j_a0 + b];
                        if (g_sum == 0.0) { continue; }
                        let mu = weights_pool[rbf0_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig0_2, fc, dfc_dr);
                        force_i = force_i + u_dir * (g_sum * rbf.y);
                    }

                    // L = 1 vector: even in `u`, so `v_net = v_i - v_j`.
                    let i_a1 = adj_i_base + sb0 + sj * b1 * 3u;
                    let j_a1 = adj_j_base + sb0 + si * b1 * 3u;
                    for (var b = 0u; b < b1; b = b + 1u) {
                        let oi = i_a1 + b * 3u;
                        let oj = j_a1 + b * 3u;
                        let v_net = vec3<f32>(
                            adj_scratch[oi] - adj_scratch[oj],
                            adj_scratch[oi + 1u] - adj_scratch[oj + 1u],
                            adj_scratch[oi + 2u] - adj_scratch[oj + 2u],
                        );
                        if (dot(v_net, v_net) == 0.0) { continue; }
                        let mu = weights_pool[rbf1_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig1_2, fc, dfc_dr);
                        let uv = dot(u_dir, v_net);
                        force_i = force_i
                            + u_dir * (rbf.y * uv)
                            + (v_net - u_dir * uv) * (rbf.x * inv_r);
                    }

                    // L = 2 quadrupole: odd in `u`, so `M_net = M_i + M_j`.
                    let i_a2 = adj_i_base + sb0 + sb1 * 3u + sj * b2 * 6u;
                    let j_a2 = adj_j_base + sb0 + sb1 * 3u + si * b2 * 6u;
                    for (var b = 0u; b < b2; b = b + 1u) {
                        let oi = i_a2 + b * 6u;
                        let oj = j_a2 + b * 6u;
                        let m_net = SymMat3(
                            adj_scratch[oi] + adj_scratch[oj],
                            adj_scratch[oi + 1u] + adj_scratch[oj + 1u],
                            adj_scratch[oi + 2u] + adj_scratch[oj + 2u],
                            adj_scratch[oi + 3u] + adj_scratch[oj + 3u],
                            adj_scratch[oi + 4u] + adj_scratch[oj + 4u],
                            adj_scratch[oi + 5u] + adj_scratch[oj + 5u],
                        );
                        let mu = weights_pool[rbf2_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig2_2, fc, dfc_dr);
                        let w = sym_mul_vec(m_net, u_dir);
                        let q = dot(u_dir, w);
                        force_i = force_i
                            + u_dir * (rbf.y * q)
                            + (w - u_dir * q) * (2.0 * rbf.x * inv_r);
                    }
                }
            }
        }
    }

    let prev = forces_strain[i];
    forces_strain[i] = vec4<f32>(prev.xyz + force_i, prev.w);
}

@compute @workgroup_size(64)
fn delta_inter_pair(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let n_atoms = u.dims_a.x;
    if (i >= n_atoms) {
        return;
    }

    let s_pair = u.dims_c.x;
    let k_pair = u.dims_c.y;
    if (k_pair == 0u) {
        return;
    }

    let pi = positions[i].xyz;
    let meta_i = atom_meta[i];
    let pair_si = meta_i.y;
    let part_i = meta_i.z;
    let is_frozen = (meta_i.w & 1u) != 0u;

    let r_cut = u.pair_params.x;
    let r_cut2 = r_cut * r_cut;
    let inv_sig2 = u.pair_params.y;
    let pair_rbf_base = u.w_bases_b.y;
    let pair_w_base = u.w_bases_b.z;

    let nx = i32(u.pair_grid.y);
    let ny = i32(u.pair_grid.z);
    let nz = i32(u.pair_grid.w);
    let cell_off_base = u.cell_bases.x;
    let cell_atm_base = u.cell_bases.y;

    let rel = (pi - u.pair_origin.xyz) * u.pair_origin.w;
    let cx = clamp(i32(floor(rel.x)), 0, nx - 1);
    let cy = clamp(i32(floor(rel.y)), 0, ny - 1);
    let cz = clamp(i32(floor(rel.z)), 0, nz - 1);

    var force_i = vec3<f32>(0.0);
    var energy_i = 0.0;

    for (var dx = -1; dx <= 1; dx = dx + 1) {
        let gx = cx + dx;
        if (gx < 0 || gx >= nx) { continue; }
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = cy + dy;
            if (gy < 0 || gy >= ny) { continue; }
            for (var dz = -1; dz <= 1; dz = dz + 1) {
                let gz = cz + dz;
                if (gz < 0 || gz >= nz) { continue; }
                let cid = u32((gx * ny + gy) * nz + gz);
                let c_start = cell_pool[cell_off_base + cid];
                let c_end = cell_pool[cell_off_base + cid + 1u];
                for (var ptr = c_start; ptr < c_end; ptr = ptr + 1u) {
                    let j = cell_pool[cell_atm_base + ptr];
                    if (j == i) { continue; }
                    let meta_j = atom_meta[j];
                    if (meta_j.z == part_i) { continue; }
                    let delta = positions[j].xyz - pi;
                    let r2 = dot(delta, delta);
                    if (r2 <= 1e-12 || r2 >= r_cut2) { continue; }

                    let r = sqrt(r2);
                    let u_dir = delta / r;
                    let cut = quintic_cutoff(r, r_cut);
                    let fc = cut.x;
                    let dfc_dr = cut.y;
                    let p_off = pair_w_base + unordered_pair_idx(pair_si, meta_j.y, s_pair) * k_pair;

                    var e_pair = 0.0;
                    var de_dr = 0.0;
                    for (var b = 0u; b < k_pair; b = b + 1u) {
                        let w = weights_pool[p_off + b];
                        if (w == 0.0) { continue; }
                        let mu = weights_pool[pair_rbf_base + b];
                        let rbf = gaussian_rbf(r, mu, inv_sig2, fc, dfc_dr);
                        e_pair = e_pair + w * rbf.x;
                        de_dr = de_dr + w * rbf.y;
                    }
                    energy_i = energy_i + 0.5 * e_pair;
                    if (!is_frozen) {
                        force_i = force_i + u_dir * de_dr;
                    }
                }
            }
        }
    }

    let prev = forces_strain[i];
    forces_strain[i] = vec4<f32>(
        select(prev.xyz + force_i, vec3<f32>(0.0), is_frozen),
        prev.w + energy_i,
    );
}

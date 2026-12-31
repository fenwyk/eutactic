// Progressive WGSL ray/path-traced studio still renderer for eutactic-app (wgpu 31 / WebGPU).
// Traces directly against world-space atomic spheres & covalent bond capsules accelerated by a
// compact 3D uniform spatial grid (Amanatides-Woo DDA, 0 recursion, 7 storage buffers <= 8 limit)
// and emits analytical primary G-buffers (albedo, surface mask, camera-space normal, relative depth)
// for real-time neural denoising.

struct PtUniforms {
    cam_eye: vec4<f32>,        // xyz = eye, w = tan(fov_y * 0.5)
    cam_right: vec4<f32>,      // xyz = right, w = aspect
    cam_up: vec4<f32>,         // xyz = up, w = floor_z
    cam_forward: vec4<f32>,    // xyz = forward, w = floor_radius
    grid_min: vec4<f32>,       // xyz = grid min AABB (Å), w = cell_size (Å)
    grid_dims: vec4<u32>,      // xyz = (nx, ny, nz), w = sphere_count
    img_params: vec4<u32>,     // x = width, y = height, z = sample_offset, w = samples_this_pass
    scene_params: vec4<f32>,   // x = is_dark (0/1), y = floor_enabled (0/1), z = key_intensity, w = max_bounces
    backdrop_rgb: vec4<f32>,   // xyz = linear backdrop RGB, w = cam_dist (Å, >= 1.0)
    out_params: vec4<u32>,     // x = out_row_stride_pixels (>= width), y = reset_accum (0/1), z = unused, w = unused
}

struct RtSphere {
    pos_r: vec4<f32>,          // xyz = world center (Å), w = radius (Å)
    color_rough: vec4<f32>,    // xyz = linear RGB albedo, w = roughness [0.08..0.85]
}

struct RtBond {
    a_r: vec4<f32>,            // xyz = start point (Å), w = radius (Å)
    b_pad: vec4<f32>,          // xyz = end point (Å), w = unused
    color_rough: vec4<f32>,    // xyz = linear RGB albedo, w = roughness
}

@group(0) @binding(0) var<uniform> u: PtUniforms;
@group(0) @binding(1) var<storage, read> spheres: array<RtSphere>;
@group(0) @binding(2) var<storage, read> bonds: array<RtBond>;
@group(0) @binding(3) var<storage, read> cell_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> cell_prims: array<u32>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> gbuf_albedo: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gbuf_normal: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const T_MAX_INF: f32 = 1.0e20;

// PCG-style deterministic 32-bit hash RNG.
fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn sample_cosine_hemisphere(n: vec3<f32>, seed: ptr<function, u32>) -> vec3<f32> {
    let u1 = rand_f32(seed);
    let u2 = rand_f32(seed);
    let r = sqrt(u1);
    let phi = TAU * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    let basis = build_onb(n);
    return normalize(basis * local);
}

fn sample_cone_dir(axis: vec3<f32>, half_angle_rad: f32, seed: ptr<function, u32>) -> vec3<f32> {
    let u1 = rand_f32(seed);
    let u2 = rand_f32(seed);
    let cos_max = cos(half_angle_rad);
    let cos_t = mix(1.0, cos_max, u1);
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    let phi = TAU * u2;
    let local = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
    let basis = build_onb(normalize(axis));
    return normalize(basis * local);
}

struct HitInfo {
    t: f32,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    is_floor: bool,
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, s: RtSphere, t_max: f32) -> f32 {
    let oc = ro - s.pos_r.xyz;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - s.pos_r.w * s.pos_r.w;
    let disc = b * b - c;
    if (disc < 0.0) {
        return -1.0;
    }
    let sd = sqrt(disc);
    let t0 = -b - sd;
    if (t0 > 1.0e-3 && t0 < t_max) {
        return t0;
    }
    return -1.0;
}

// Analytical open cylinder + hemispherical-capped capsule intersection for covalent bonds.
fn intersect_bond(ro: vec3<f32>, rd: vec3<f32>, bnd: RtBond, t_max: f32) -> vec4<f32> {
    let pa = bnd.a_r.xyz;
    let pb = bnd.b_pad.xyz;
    let r = bnd.a_r.w;
    let ba = pb - pa;
    let oa = ro - pa;
    let baba = dot(ba, ba);
    if (baba < 1.0e-8) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }
    let bard = dot(ba, rd);
    let baoa = dot(ba, oa);
    let rdoa = dot(rd, oa);
    let oaoa = dot(oa, oa);

    let qa = baba - bard * bard;
    let qb = baba * rdoa - baoa * bard;
    let qc = baba * oaoa - baoa * baoa - r * r * baba;
    let h = qb * qb - qa * qc;
    if (h >= 0.0 && qa > 1.0e-8) {
        let t = (-qb - sqrt(h)) / qa;
        if (t > 1.0e-3 && t < t_max) {
            let y = baoa + t * bard;
            if (y > 0.0 && y < baba) {
                let n = normalize((oa + t * rd - ba * (y / baba)) / r);
                return vec4<f32>(t, n.x, n.y, n.z);
            }
        }
    }
    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
}

fn ray_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), tmin.z);
    let exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(enter, exit);
}

fn trace_grid(ro: vec3<f32>, rd: vec3<f32>, t_limit: f32, shadow_only: bool) -> HitInfo {
    var hit: HitInfo;
    hit.t = t_limit;
    hit.normal = vec3<f32>(0.0, 0.0, 1.0);
    hit.albedo = vec3<f32>(0.0);
    hit.roughness = 0.35;
    hit.is_floor = false;

    let nx = i32(u.grid_dims.x);
    let ny = i32(u.grid_dims.y);
    let nz = i32(u.grid_dims.z);
    let cell_size = u.grid_min.w;
    let g_min = u.grid_min.xyz;
    let g_max = g_min + vec3<f32>(f32(nx), f32(ny), f32(nz)) * cell_size;

    let safe_rd = vec3<f32>(
        select(rd.x, select(-1.0e-7, 1.0e-7, rd.x >= 0.0), abs(rd.x) < 1.0e-7),
        select(rd.y, select(-1.0e-7, 1.0e-7, rd.y >= 0.0), abs(rd.y) < 1.0e-7),
        select(rd.z, select(-1.0e-7, 1.0e-7, rd.z >= 0.0), abs(rd.z) < 1.0e-7),
    );
    let inv_rd = 1.0 / safe_rd;
    let box_t = ray_aabb(ro, inv_rd, g_min, g_max);
    if (box_t.y < max(box_t.x, 1.0e-3) || box_t.x >= hit.t) {
        return hit;
    }

    let t_start = max(box_t.x, 1.0e-3);
    let t_end = min(box_t.y, hit.t);
    let p_start = ro + rd * (t_start + 1.0e-4);
    let rel = (p_start - g_min) / cell_size;
    var cx = clamp(i32(floor(rel.x)), 0, nx - 1);
    var cy = clamp(i32(floor(rel.y)), 0, ny - 1);
    var cz = clamp(i32(floor(rel.z)), 0, nz - 1);

    let step_x = select(-1, 1, safe_rd.x >= 0.0);
    let step_y = select(-1, 1, safe_rd.y >= 0.0);
    let step_z = select(-1, 1, safe_rd.z >= 0.0);

    let next_bx = g_min.x + f32(cx + select(0, 1, step_x > 0)) * cell_size;
    let next_by = g_min.y + f32(cy + select(0, 1, step_y > 0)) * cell_size;
    let next_bz = g_min.z + f32(cz + select(0, 1, step_z > 0)) * cell_size;

    var t_max_x = (next_bx - ro.x) * inv_rd.x;
    var t_max_y = (next_by - ro.y) * inv_rd.y;
    var t_max_z = (next_bz - ro.z) * inv_rd.z;

    let t_delta_x = abs(cell_size * inv_rd.x);
    let t_delta_y = abs(cell_size * inv_rd.y);
    let t_delta_z = abs(cell_size * inv_rd.z);

    let sphere_count = u.grid_dims.w;
    let max_steps = u32(nx + ny + nz + 4);

    for (var iter = 0u; iter < max_steps; iter = iter + 1u) {
        let cell_idx = u32((cz * ny + cy) * nx + cx);
        let range = cell_ranges[cell_idx];
        let start = range.x;
        let count = range.y;

        for (var k = 0u; k < count; k = k + 1u) {
            let pid = cell_prims[start + k];
            if (pid < sphere_count) {
                let s = spheres[pid];
                let t = intersect_sphere(ro, rd, s, hit.t);
                if (t > 0.0) {
                    hit.t = t;
                    if (shadow_only) {
                        return hit;
                    }
                    let hp = ro + rd * t;
                    hit.normal = normalize(hp - s.pos_r.xyz);
                    hit.albedo = s.color_rough.xyz;
                    hit.roughness = s.color_rough.w;
                    hit.is_floor = false;
                }
            } else {
                let bnd = bonds[pid - sphere_count];
                let res = intersect_bond(ro, rd, bnd, hit.t);
                if (res.x > 0.0) {
                    hit.t = res.x;
                    if (shadow_only) {
                        return hit;
                    }
                    hit.normal = res.yzw;
                    hit.albedo = bnd.color_rough.xyz;
                    hit.roughness = bnd.color_rough.w;
                    hit.is_floor = false;
                }
            }
        }

        let t_next = min(t_max_x, min(t_max_y, t_max_z));
        if (hit.t <= t_next || t_next > t_end) {
            break;
        }

        if (t_max_x <= t_max_y && t_max_x <= t_max_z) {
            cx += step_x;
            t_max_x += t_delta_x;
            if (cx < 0 || cx >= nx) {
                break;
            }
        } else if (t_max_y <= t_max_z) {
            cy += step_y;
            t_max_y += t_delta_y;
            if (cy < 0 || cy >= ny) {
                break;
            }
        } else {
            cz += step_z;
            t_max_z += t_delta_z;
            if (cz < 0 || cz >= nz) {
                break;
            }
        }
    }

    return hit;
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, shadow_only: bool) -> HitInfo {
    var hit = trace_grid(ro, rd, T_MAX_INF, shadow_only);
    if (shadow_only && hit.t < T_MAX_INF) {
        return hit;
    }

    // Subtle matte studio optical-bench floor disk underneath the assembly catching soft contact shadows.
    if (!shadow_only && u.scene_params.y > 0.5 && rd.z < -1.0e-4) {
        let floor_z = u.cam_up.w;
        let t_floor = (floor_z - ro.z) / rd.z;
        if (t_floor > 1.0e-3 && t_floor < hit.t) {
            let hp = ro + rd * t_floor;
            let center_xy = (u.grid_min.xyz.xy + (u.grid_min.xyz.xy + vec2<f32>(f32(u.grid_dims.x), f32(u.grid_dims.y)) * u.grid_min.w)) * 0.5;
            let dist = length(hp.xy - center_xy);
            let floor_r = max(u.cam_forward.w, 12.0);
            if (dist < floor_r) {
                hit.t = t_floor;
                hit.normal = vec3<f32>(0.0, 0.0, 1.0);
                let base_floor = select(vec3<f32>(0.76, 0.80, 0.85), vec3<f32>(0.025, 0.032, 0.044), u.scene_params.x > 0.5);
                hit.albedo = base_floor;
                hit.roughness = 0.72;
                hit.is_floor = true;
            }
        }
    }

    return hit;
}

fn eval_studio_sky(rd: vec3<f32>, is_primary: bool, is_spec_bounce: bool) -> vec3<f32> {
    let is_dark = u.scene_params.x > 0.5;
    if (is_primary) {
        // Subtle vertical vignette matching the Lattice workbench optical bench.
        let grad = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
        let top_boost = select(vec3<f32>(1.04, 1.05, 1.07), vec3<f32>(1.28, 1.38, 1.55), is_dark);
        let bot_dim = select(vec3<f32>(0.90, 0.92, 0.95), vec3<f32>(0.72, 0.78, 0.86), is_dark);
        return u.backdrop_rgb.xyz * mix(bot_dim, top_boost, grad);
    }
    // Environment studio dome illumination for indirect bounces & dielectric reflections.
    // Diffuse bounces already evaluate key & rim softboxes via NEE; only glossy clearcoat
    // bounces sample the studio softbox lobes so direct lights are never double-counted.
    let up_t = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
    var env = select(
        mix(vec3<f32>(0.22, 0.24, 0.27), vec3<f32>(0.42, 0.46, 0.52), up_t),
        mix(vec3<f32>(0.06, 0.075, 0.10), vec3<f32>(0.20, 0.25, 0.33), up_t),
        is_dark,
    );
    if (is_spec_bounce) {
        let key_dir = normalize(vec3<f32>(0.55, 0.45, 0.70));
        let rim_dir = normalize(vec3<f32>(-0.62, -0.34, 0.68));
        let key_spot = pow(max(dot(rd, key_dir), 0.0), 20.0);
        let rim_spot = pow(max(dot(rd, rim_dir), 0.0), 12.0);
        env += vec3<f32>(1.04, 1.00, 0.94) * key_spot * 0.72;
        env += vec3<f32>(0.68, 0.84, 1.08) * rim_spot * 0.36;
    }
    return env;
}

@compute @workgroup_size(8, 8, 1)
fn cs_pathtrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.img_params.x;
    let h = u.img_params.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let pix_idx = gid.y * w + gid.x;
    let sample_offset = u.img_params.z;
    let spp_pass = max(u.img_params.w, 1u);
    let max_bounces = u32(clamp(u.scene_params.w, 1.0, 4.0));

    let eye = u.cam_eye.xyz;
    let tan_half_fov = u.cam_eye.w;
    let right = u.cam_right.xyz;
    let aspect = u.cam_right.w;
    let up = u.cam_up.xyz;
    let forward = u.cam_forward.xyz;
    let inv_cam_dist = 1.0 / max(u.backdrop_rgb.w, 1.0);

    let key_dir = normalize(vec3<f32>(0.55, 0.45, 0.70));
    let rim_dir = normalize(vec3<f32>(-0.62, -0.34, 0.68));

    // Per-pixel Cranley-Patterson shift for stratified R2 low-discrepancy sub-pixel AA.
    let cp_hash = pcg_hash(pix_idx * 374761393u + 668265263u);
    let cp_x = f32(cp_hash & 0xFFFFu) * (1.0 / 65536.0);
    let cp_y = f32((cp_hash >> 16u) & 0xFFFFu) * (1.0 / 65536.0);

    var sum_rad = vec3<f32>(0.0);
    var sum_albedo = vec3<f32>(0.0);
    var sum_surface = 0.0;
    var sum_cam_n = vec3<f32>(0.0);
    var sum_rel_depth = 0.0;

    for (var s = 0u; s < spp_pass; s = s + 1u) {
        let global_s = sample_offset + s;
        var seed = pcg_hash(pix_idx * 1973u + global_s * 9277u + 26699u);
        let sf = f32(global_s);
        let jx = fract(cp_x + sf * 0.7548776662);
        let jy = fract(cp_y + sf * 0.5698402910);
        let ndc_x = ((f32(gid.x) + jx) / f32(w)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(gid.y) + jy) / f32(h)) * 2.0;

        var ro = eye;
        var rd = normalize(forward + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov));
        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var last_was_spec = false;

        for (var bounce = 0u; bounce <= max_bounces; bounce = bounce + 1u) {
            let hit = trace_scene(ro, rd, false);
            if (hit.t >= T_MAX_INF * 0.5) {
                let sky = eval_studio_sky(rd, bounce == 0u, last_was_spec);
                rad += throughput * sky;
                if (bounce == 0u) {
                    sum_albedo += sky;
                }
                break;
            }

            let hp = ro + rd * hit.t;
            let n = select(hit.normal, -hit.normal, dot(hit.normal, rd) > 0.0);
            let v = -rd;
            let ndv = max(dot(n, v), 0.001);

            // Smooth radial fade on studio optical bench so contact shadow melts cleanly into backdrop.
            if (hit.is_floor && bounce == 0u) {
                let center_xy = (u.grid_min.xyz.xy + (u.grid_min.xyz.xy + vec2<f32>(f32(u.grid_dims.x), f32(u.grid_dims.y)) * u.grid_min.w)) * 0.5;
                let dist = length(hp.xy - center_xy);
                let floor_r = max(u.cam_forward.w, 12.0);
                let edge_fade = smoothstep(floor_r * 0.38, floor_r, dist);
                // Shadow ray toward overhead softbox + ambient visibility estimate for bench contact shadow.
                let l_key = sample_cone_dir(key_dir, 0.28, &seed);
                let sh_hit = trace_scene(hp + n * 0.04, l_key, true);
                let key_vis = select(0.0, 1.0, sh_hit.t >= T_MAX_INF * 0.5);
                let ao_dir = sample_cosine_hemisphere(n, &seed);
                let ao_hit = trace_scene(hp + n * 0.04, ao_dir, true);
                let ao_vis = select(0.0, 1.0, ao_hit.t >= T_MAX_INF * 0.5);
                let shadow_factor = mix(0.26, 1.0, 0.58 * ao_vis + 0.42 * key_vis);
                let bg = eval_studio_sky(rd, true, false);
                let bench_col = bg * shadow_factor;
                rad += throughput * mix(bench_col, bg, edge_fade);

                // Emit primary G-buffer: floor albedo = unshadowed bg so rad/albedo == shadow_factor.
                sum_albedo += bg;
                sum_cam_n += vec3<f32>(dot(n, right), dot(n, up), dot(n, -forward));
                sum_rel_depth += hit.t * inv_cam_dist;
                break;
            }

            if (bounce == 0u) {
                sum_albedo += hit.albedo;
                sum_surface += 1.0;
                sum_cam_n += vec3<f32>(dot(n, right), dot(n, up), dot(n, -forward));
                sum_rel_depth += hit.t * inv_cam_dist;
            }

            // Next-Event Estimation: warm overhead softbox area light (silky soft shadows).
            let l_key = sample_cone_dir(key_dir, 0.20, &seed);
            let ndl_key = max(dot(n, l_key), 0.0);
            if (ndl_key > 0.0) {
                let sh = trace_scene(hp + n * 0.03, l_key, true);
                if (sh.t >= T_MAX_INF * 0.5) {
                    let h_vec = normalize(l_key + v);
                    let ndh = max(dot(n, h_vec), 0.0);
                    let spec_exp = mix(96.0, 18.0, hit.roughness);
                    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
                    let spec_lobe = pow(ndh, spec_exp) * (spec_exp + 2.0) * (0.045 / TAU) * (0.5 + fresnel * 1.5);
                    let key_radiance = vec3<f32>(1.04, 1.00, 0.94) * u.scene_params.z;
                    rad += throughput * key_radiance * ndl_key * (hit.albedo * (1.0 / PI) * (1.0 - fresnel * 0.5) + vec3<f32>(spec_lobe));
                }
            }

            // Secondary cool fill softbox for sculptural studio modeling in crevices.
            let l_rim = sample_cone_dir(rim_dir, 0.34, &seed);
            let ndl_rim = max(dot(n, l_rim), 0.0);
            if (ndl_rim > 0.0) {
                let sh_r = trace_scene(hp + n * 0.03, l_rim, true);
                if (sh_r.t >= T_MAX_INF * 0.5) {
                    let rim_radiance = vec3<f32>(0.72, 0.86, 1.08) * (u.scene_params.z * 0.30);
                    rad += throughput * rim_radiance * ndl_rim * hit.albedo * (1.0 / PI);
                }
            }

            if (bounce == max_bounces) {
                break;
            }

            // Dielectric satin BSDF bounce selection (Fresnel clearcoat glossy vs. cosine diffuse).
            let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
            let spec_prob = clamp(fresnel * 1.6 + 0.06, 0.06, 0.45);
            if (rand_f32(&seed) < spec_prob) {
                let refl = reflect(rd, n);
                let next_dir = normalize(refl + sample_cosine_hemisphere(n, &seed) * (hit.roughness * 0.38));
                if (dot(next_dir, n) <= 0.0) {
                    break;
                }
                throughput *= vec3<f32>(fresnel / spec_prob) * 0.85;
                ro = hp + n * 0.03;
                rd = next_dir;
                last_was_spec = true;
            } else {
                let next_dir = sample_cosine_hemisphere(n, &seed);
                throughput *= hit.albedo * ((1.0 - fresnel) / (1.0 - spec_prob));
                ro = hp + n * 0.03;
                rd = next_dir;
                last_was_spec = false;
            }

            // Clamp fireflies for clean low-sample convergence.
            throughput = min(throughput, vec3<f32>(1.5));
        }

        sum_rad += min(rad, vec3<f32>(8.0));
    }

    if (u.out_params.y != 0u) {
        accum[pix_idx] = vec4<f32>(sum_rad, f32(spp_pass));
        gbuf_albedo[pix_idx] = vec4<f32>(sum_albedo, sum_surface);
        gbuf_normal[pix_idx] = vec4<f32>(sum_cam_n, sum_rel_depth);
    } else {
        let prev = accum[pix_idx];
        accum[pix_idx] = vec4<f32>(prev.rgb + sum_rad, prev.w + f32(spp_pass));
        gbuf_albedo[pix_idx] = gbuf_albedo[pix_idx] + vec4<f32>(sum_albedo, sum_surface);
        gbuf_normal[pix_idx] = gbuf_normal[pix_idx] + vec4<f32>(sum_cam_n, sum_rel_depth);
    }
}

//! Analytical 3D viewport ray-picking, gizmo axis projection, and marquee selection.

use glam::Vec3;

use super::{
    AtomicRenderer, ShapeFillHandle, ShapeFillOverlay, TransformGizmoAxis, TransformGizmoMode,
    ViewportSettings, compute_cutaway_clip_bounds,
};

impl AtomicRenderer {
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
        self.gizmo_dir_drag_delta_a(u0, v0, u1, v1, origin, axis.unit_dir())
    }

    /// Projects a viewport pointer drag from `(u0, v0)` to `(u1, v1)` onto the 3D world line
    /// passing through `origin` along arbitrary unit vector `world_dir`, returning the signed
    /// displacement in Ångströms.
    #[must_use]
    pub fn gizmo_dir_drag_delta_a(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        origin: Vec3,
        world_dir: Vec3,
    ) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let dir = world_dir.normalize_or(Vec3::Z);
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let (ro0, rd0) = self.camera.ray_from_uv(u0, v0, aspect);
        let (ro1, rd1) = self.camera.ray_from_uv(u1, v1, aspect);
        let t0 = closest_axis_param_to_ray(origin, dir, ro0, rd0);
        let t1 = closest_axis_param_to_ray(origin, dir, ro1, rd1);
        (t1 - t0).clamp(-40.0, 40.0)
    }

    /// Computes the signed rotation delta (degrees) around `world_axis` centered at `origin` for
    /// a pointer drag from `(u0, v0)` to `(u1, v1)`. Projects onto the ring plane directly when
    /// well-conditioned, and falls back smoothly to screen horizontal drag when viewing the ring
    /// nearly edge-on.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn gizmo_ring_drag_angle_deg(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        dx_px: f32,
        origin: Vec3,
        world_axis: Vec3,
    ) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let axis = world_axis.normalize_or(Vec3::Z);
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let (ro0, rd0) = self.camera.ray_from_uv(u0, v0, aspect);
        let (ro1, rd1) = self.camera.ray_from_uv(u1, v1, aspect);
        let denom0 = rd0.dot(axis);
        let denom1 = rd1.dot(axis);
        if denom0.abs() >= 0.14 && denom1.abs() >= 0.14 {
            let t0 = (origin - ro0).dot(axis) / denom0;
            let t1 = (origin - ro1).dot(axis) / denom1;
            if t0 > 0.0 && t1 > 0.0 {
                let p0 = ro0 + rd0 * t0 - origin;
                let p1 = ro1 + rd1 * t1 - origin;
                if p0.length_squared() > 0.25 && p1.length_squared() > 0.25 {
                    let n0 = p0.normalize();
                    let n1 = p1.normalize();
                    let sin_a = n0.cross(n1).dot(axis);
                    let cos_a = n0.dot(n1).clamp(-1.0, 1.0);
                    return sin_a.atan2(cos_a).to_degrees().clamp(-45.0, 45.0);
                }
            }
        }
        (dx_px * 0.45).clamp(-45.0, 45.0)
    }

    /// Ray-picks one of the 10 interactive handles (`Center`, `±X/±Y/±Z` faces, or `Rotate X/Y/Z`
    /// rings) on a 3D Box / Cylinder / Sphere reference wireframe at normalized viewport UV `(u, v)`.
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
        for handle in ShapeFillHandle::FACE_HANDLES {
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
        if let Some((h, _)) = best {
            return Some(h);
        }
        // Test the 3 outer RGB analytical rotation rings.
        let ring_r = overlay.rotation_ring_radius();
        let ring_tol = (ring_r * 0.14).clamp(0.95, 3.2);
        for handle in ShapeFillHandle::ROTATE_HANDLES {
            let Some(local_axis) = handle.rotation_axis_local() else {
                continue;
            };
            let n = (overlay.rotation * local_axis).normalize_or(local_axis);
            let denom = rd.dot(n);
            if denom.abs() < 1.0e-4 {
                continue;
            }
            let ray_t = (overlay.center - ro).dot(n) / denom;
            if ray_t <= 0.0 {
                continue;
            }
            let hit_p = ro + rd * ray_t;
            let radial_err = ((hit_p - overlay.center).length() - ring_r).abs();
            if radial_err <= ring_tol && best.is_none_or(|(_, bt)| ray_t < bt) {
                best = Some((handle, ray_t));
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

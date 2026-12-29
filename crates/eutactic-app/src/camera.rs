//! Smooth 3D orbit/pan/zoom camera with bounds framing and ray unprojection for atom picking.

use eutactic_core::Aabb;
use glam::{Mat4, Vec3, Vec4};

/// Perspective orbit camera operating in Ångström world coordinates.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    /// Target focal point in Ångströms.
    pub target: Vec3,
    /// Horizontal yaw angle in radians.
    pub yaw: f32,
    /// Vertical pitch angle in radians (`-1.52..=1.52`).
    pub pitch: f32,
    /// Distance from `target` in Ångströms.
    pub distance: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Bounding radius of the loaded assembly in Ångströms (governs dynamic far plane & zoom-out cap).
    pub scene_radius: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.65,
            pitch: 0.42,
            distance: 78.0,
            fov_y: 42.0_f32.to_radians(),
            scene_radius: 40.0,
        }
    }
}

impl OrbitCamera {
    /// Closest allowed orbit distance in Ångströms (frames a single covalent bond / reactive tip up close).
    pub const MIN_DISTANCE: f32 = 2.0;

    /// Baseline maximum orbit distance in Ångströms (`250 nm`), scaled up dynamically for larger imports.
    pub const BASE_MAX_DISTANCE: f32 = 2_500.0;

    /// Maximum allowed orbit distance scaled dynamically to the loaded assembly's bounding radius.
    #[must_use]
    pub fn max_distance(&self) -> f32 {
        (self.scene_radius * 8.0).max(Self::BASE_MAX_DISTANCE)
    }

    /// Clamps any camera distance (e.g. restored bookmark, project bundle, or recipe hint) into
    /// `[MIN_DISTANCE, max_distance()]`.
    #[must_use]
    pub fn clamp_distance(&self, distance: f32) -> f32 {
        distance.clamp(Self::MIN_DISTANCE, self.max_distance())
    }

    /// Updates [`Self::scene_radius`] from an assembly bounding box without moving the camera pose.
    pub fn set_scene_bounds(&mut self, bounds: Aabb) {
        self.scene_radius = (bounds.size().length() * 0.5).max(5.0) as f32;
    }

    /// Dynamic near clip plane in Ångströms scaled to the current camera distance.
    #[must_use]
    pub fn near_plane(&self) -> f32 {
        (self.distance * 0.01).clamp(0.05, 2.0)
    }

    /// Dynamic far clip plane in Ångströms scaled to both camera distance and assembly radius.
    #[must_use]
    pub fn far_plane(&self) -> f32 {
        (self.distance * 16.0)
            .max(self.scene_radius * 4.5 + self.distance)
            .max(1_000.0)
    }

    /// Visible vertical span at the camera focal plane (`target`) in Ångströms.
    #[must_use]
    pub fn visible_vertical_span(&self) -> f32 {
        2.0 * self.distance * (self.fov_y * 0.5).tan()
    }

    /// Computes the camera eye position in world space.
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let dir = Vec3::new(cp * self.yaw.cos(), cp * self.yaw.sin(), self.pitch.sin());
        self.target + dir * self.distance
    }

    /// Right-handed camera basis `(right, up, forward)`.
    #[must_use]
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.eye()).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Z).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        (right, up, forward)
    }

    /// View matrix (`world -> view`).
    #[must_use]
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Z)
    }

    /// Perspective projection matrix (`view -> clip`, WebGPU `[0, 1]` depth range).
    #[must_use]
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(
            self.fov_y,
            aspect.max(0.1),
            self.near_plane(),
            self.far_plane(),
        )
    }

    /// Orbits the camera by pointer delta `(dx, dy)` in logical pixels.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(-1.52, 1.52);
    }

    /// Pans the focal target parallel to the view plane.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let (right, up, _) = self.basis();
        let scale = 2.0 * self.distance * (self.fov_y * 0.5).tan() / viewport_height.max(1.0);
        self.target -= right * (dx * scale);
        self.target += up * (dy * scale);
    }

    /// Converts a normalized logical-pixel scroll delta (`> 0` zooms in) into a multiplicative
    /// distance factor (`< 1` zooms in, `> 1` zooms out).
    ///
    /// Expects `lumina::ScrollEvent::scroll_up_amount()`, where macOS trackpad frames emit
    /// small continuous pixel deltas (`~2–12 px`, ~1–5% zoom per frame) and a discrete mouse
    /// wheel notch emits `~32 px` (~12% zoom).
    #[must_use]
    pub fn scroll_zoom_factor(scroll_up_px: f32) -> f32 {
        (-scroll_up_px * 0.004).exp().clamp(0.78, 1.28)
    }

    /// Converts a native trackpad pinch magnification delta (`> 0` zooms in) into a
    /// multiplicative distance factor (`< 1` zooms in, `> 1` zooms out).
    #[must_use]
    pub fn pinch_zoom_factor(magnify_delta: f32) -> f32 {
        (-magnify_delta).exp().clamp(0.75, 1.35)
    }

    /// Multiplicative zoom around `target`. When already at [`Self::MIN_DISTANCE`] and still
    /// zooming in (`factor < 1.0`), smoothly dollies `target` forward along the 3D view direction
    /// so zooming into bearing cavities, gear meshes, or active sites never hits an invisible wall.
    pub fn zoom_by_factor(&mut self, factor: f32) {
        if factor < 1.0 && self.distance <= Self::MIN_DISTANCE * 1.05 {
            let (_, _, forward) = self.basis();
            let step = (1.0 - factor).clamp(0.01, 0.30) * 6.0;
            self.target += forward * step;
            self.distance = Self::MIN_DISTANCE;
        } else {
            self.distance = self.clamp_distance(self.distance * factor);
        }
    }

    /// Zooms smoothly by a normalized logical-pixel scroll delta (`> 0` zooms in).
    pub fn zoom(&mut self, scroll_up_px: f32) {
        self.zoom_by_factor(Self::scroll_zoom_factor(scroll_up_px));
    }

    /// Zooms smoothly by a native trackpad pinch magnification delta (`> 0` zooms in).
    pub fn zoom_pinch(&mut self, magnify_delta: f32) {
        self.zoom_by_factor(Self::pinch_zoom_factor(magnify_delta));
    }

    /// Cursor-anchored 3D multiplicative zoom: keeps `world_anchor` visually stationary at its
    /// projected screen UV while zooming in or out, and smoothly dollies toward `world_anchor`
    /// along the cursor ray if already at [`Self::MIN_DISTANCE`].
    pub fn zoom_toward(&mut self, world_anchor: Vec3, factor: f32) {
        if !world_anchor.is_finite() {
            self.zoom_by_factor(factor);
            return;
        }
        if factor < 1.0 && self.distance <= Self::MIN_DISTANCE * 1.05 {
            let (_, _, forward) = self.basis();
            let to_anchor = world_anchor - self.eye();
            let dir = if to_anchor.dot(forward) > 1.0e-4 {
                to_anchor.normalize_or(forward)
            } else {
                forward
            };
            let step = (1.0 - factor).clamp(0.01, 0.30) * 6.0;
            self.target += dir * step;
            self.distance = Self::MIN_DISTANCE;
            return;
        }

        let old_d = self.distance.max(1.0e-3);
        let new_d = self.clamp_distance(old_d * factor);
        let ratio = new_d / old_d;
        let offset = world_anchor - self.target;
        let max_anchor_dist = self.scene_radius.max(old_d) * 4.0;
        if offset.length_squared() <= max_anchor_dist * max_anchor_dist {
            self.target = world_anchor + (self.target - world_anchor) * ratio;
        }
        self.distance = new_d;
    }

    /// Frames an assembly bounding box cleanly inside the viewport.
    pub fn fit_bounds(&mut self, bounds: Aabb) {
        self.set_scene_bounds(bounds);
        let center = bounds.center();
        self.target = Vec3::new(center.x as f32, center.y as f32, center.z as f32);
        self.distance =
            (self.scene_radius / (self.fov_y * 0.5).sin() * 1.15).clamp(12.0, self.max_distance());
        self.yaw = 0.68;
        self.pitch = 0.40;
    }

    /// Smoothly frames `bounds` inside the viewport while preserving the user's current orbit
    /// orientation (`yaw` / `pitch`) so activating 3D Box Fill never jolts the viewing angle.
    pub fn frame_bounds_preserving_angles(&mut self, bounds: Aabb) {
        self.set_scene_bounds(bounds);
        let center = bounds.center();
        self.target = Vec3::new(center.x as f32, center.y as f32, center.z as f32);
        let needed =
            (self.scene_radius / (self.fov_y * 0.5).sin() * 1.28).clamp(16.0, self.max_distance());
        self.distance = self.clamp_distance(needed);
    }

    /// Smoothly focuses a specific 3D point (e.g. a clicked Atomic DRC violation or part center).
    pub fn focus_point(&mut self, pos: [f64; 3], zoom_distance: f32) {
        self.target = Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32);
        self.distance = self.clamp_distance(zoom_distance);
    }

    /// Unprojects normalized viewport UV `(u, v)` into the camera-facing focal plane passing
    /// through [`Self::target`], providing an O(1) 3D anchor for cursor-anchored zoom.
    #[must_use]
    pub fn zoom_anchor_at_uv(&self, u: f32, v: f32, aspect: f32) -> Option<Vec3> {
        self.ray_plane_intersection_at_uv(u, v, aspect, self.target)
    }

    /// Unprojects normalized viewport UV `[0, 1]²` (top-left origin) into `(ray_origin, ray_dir)`.
    #[must_use]
    pub fn ray_from_uv(&self, u: f32, v: f32, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = u * 2.0 - 1.0;
        let ndc_y = 1.0 - v * 2.0;
        let inv_vp = (self.proj_matrix(aspect) * self.view_matrix()).inverse();
        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near_p = near_clip.truncate() / near_clip.w.max(1e-6);
        let far_p = far_clip.truncate() / far_clip.w.max(1e-6);
        let dir = (far_p - near_p).normalize_or(Vec3::NEG_Z);
        (self.eye(), dir)
    }

    /// Intersects the screen ray at normalized UV `(u, v)` with the camera-facing plane passing
    /// through `plane_point` (Ångströms), enabling 1:1 view-plane atom sculpting at any orbit angle.
    #[must_use]
    pub fn ray_plane_intersection_at_uv(
        &self,
        u: f32,
        v: f32,
        aspect: f32,
        plane_point: Vec3,
    ) -> Option<Vec3> {
        let (_, _, forward) = self.basis();
        let (ray_o, ray_d) = self.ray_from_uv(u, v, aspect);
        let denom = ray_d.dot(forward);
        if denom.abs() < 1.0e-5 {
            return None;
        }
        let t = (plane_point - ray_o).dot(forward) / denom;
        (t > 0.0).then_some(ray_o + ray_d * t)
    }

    /// Projects a world-space 3D point (`Å`) into normalized viewport UV `[0, 1]²` (top-left origin),
    /// returning `None` if the point lies behind the camera near plane.
    #[must_use]
    pub fn project_to_uv(&self, world_pos: Vec3, aspect: f32) -> Option<[f32; 2]> {
        let clip = self.proj_matrix(aspect)
            * self.view_matrix()
            * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        if clip.w <= 1.0e-5 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;
        if !(0.0..=1.0).contains(&ndc_z) {
            return None;
        }
        Some([(ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_plane_intersection_center_uv_hits_target() {
        let cam = OrbitCamera::default();
        let hit = cam
            .ray_plane_intersection_at_uv(0.5, 0.5, 16.0 / 9.0, cam.target)
            .expect("center ray hits target plane");
        assert!(
            hit.distance(cam.target) < 1.0e-3,
            "expected center hit near target {}, got {}",
            cam.target,
            hit
        );
    }

    #[test]
    fn trackpad_scroll_zoom_is_fine_grained_and_invertible() {
        let mut cam = OrbitCamera::default();
        let start = cam.distance;

        // Typical macOS trackpad tick (~4 px) should move distance by < 2%, not clamp at 35%.
        cam.zoom(4.0);
        let step_ratio = cam.distance / start;
        assert!(
            step_ratio < 1.0 && step_ratio > 0.98,
            "expected gentle trackpad zoom step, got ratio {step_ratio:.4}"
        );

        // Equal opposite scroll restores exact starting distance.
        cam.zoom(-4.0);
        assert!(
            (cam.distance - start).abs() < 1e-4,
            "expected invertible scroll zoom, got {} vs {start}",
            cam.distance
        );
    }

    #[test]
    fn mouse_wheel_and_pinch_zoom_scale_smoothly() {
        let mut wheel_cam = OrbitCamera::default();
        let start = wheel_cam.distance;
        // Discrete wheel notch (~32 px in Lumina's scroll_up_amount) zooms in ~12%.
        wheel_cam.zoom(32.0);
        let wheel_ratio = wheel_cam.distance / start;
        assert!(
            (0.84..=0.92).contains(&wheel_ratio),
            "expected ~12% mouse wheel step, got ratio {wheel_ratio:.4}"
        );

        let mut pinch_cam = OrbitCamera::default();
        pinch_cam.zoom_pinch(0.1);
        assert!(pinch_cam.distance < start);
        pinch_cam.zoom_pinch(-0.1);
        assert!((pinch_cam.distance - start).abs() < 1e-4);
    }

    #[test]
    fn zoom_toward_keeps_3d_anchor_projected_stationary_and_is_invertible() {
        let aspect = 16.0 / 9.0;
        let mut cam = OrbitCamera {
            target: Vec3::new(10.0, -5.0, 12.0),
            yaw: 0.72,
            pitch: 0.55,
            distance: 90.0,
            ..OrbitCamera::default()
        };
        let u = 0.73;
        let v = 0.28;
        let anchor = cam
            .zoom_anchor_at_uv(u, v, aspect)
            .expect("off-center ray hits focal plane");

        let project_ndc = |c: &OrbitCamera, p: Vec3| -> (f32, f32) {
            let clip = c.proj_matrix(aspect) * c.view_matrix() * Vec4::new(p.x, p.y, p.z, 1.0);
            (clip.x / clip.w, clip.y / clip.w)
        };
        let (ndc_x0, ndc_y0) = project_ndc(&cam, anchor);
        let start_target = cam.target;
        let start_dist = cam.distance;

        cam.zoom_toward(anchor, 0.55);
        assert!((cam.distance - start_dist * 0.55).abs() < 1e-3);
        let (ndc_x1, ndc_y1) = project_ndc(&cam, anchor);
        assert!(
            (ndc_x1 - ndc_x0).abs() < 1e-4 && (ndc_y1 - ndc_y0).abs() < 1e-4,
            "3D anchor drifted in screen NDC: ({ndc_x0:.5}, {ndc_y0:.5}) -> ({ndc_x1:.5}, {ndc_y1:.5})"
        );

        // Exact inverse factor restores original target and distance.
        cam.zoom_toward(anchor, 1.0 / 0.55);
        assert!(
            (cam.distance - start_dist).abs() < 1e-3 && cam.target.distance(start_target) < 1e-3,
            "zoom_toward should be invertible: dist {} vs {start_dist}, target {} vs {start_target}",
            cam.distance,
            cam.target
        );
    }

    #[test]
    fn zoom_in_at_min_distance_dollies_forward_in_full_3d() {
        let mut cam = OrbitCamera {
            target: Vec3::new(0.0, 0.0, 10.0),
            yaw: 0.4,
            pitch: 0.75,
            distance: OrbitCamera::MIN_DISTANCE,
            ..OrbitCamera::default()
        };
        let before = cam.target;
        let (_, _, forward) = cam.basis();
        cam.zoom_by_factor(0.8);
        assert!((cam.distance - OrbitCamera::MIN_DISTANCE).abs() < 1e-5);
        let moved = cam.target - before;
        assert!(
            moved.length() > 0.5 && moved.normalize().dot(forward) > 0.999,
            "expected forward 3D dolly at MIN_DISTANCE, moved={moved}"
        );
        // Must move freely in Z (no 2.5D slab clamp).
        assert!(
            (cam.target.z - before.z).abs() > 0.3,
            "3D dolly must allow Z movement at non-zero pitch: {} -> {}",
            before.z,
            cam.target.z
        );
    }

    #[test]
    fn dynamic_scene_radius_scales_bounds_far_plane_and_focus_point() {
        let mut cam = OrbitCamera::default();
        let big_bounds = Aabb {
            min: glam::DVec3::splat(-600.0),
            max: glam::DVec3::splat(600.0),
        };
        cam.fit_bounds(big_bounds);
        assert!(cam.scene_radius > 1_000.0);
        assert!(
            cam.max_distance() > 8_000.0,
            "max_distance should scale past 2500 Å for large imports, got {}",
            cam.max_distance()
        );
        assert!(
            cam.far_plane() > cam.scene_radius * 4.0,
            "far_plane {} must clear giant scene radius {}",
            cam.far_plane(),
            cam.scene_radius
        );

        // focus_point must honor large-part distances (> 120 Å) up to max_distance().
        cam.focus_point([10.0, 20.0, 30.0], 240.0);
        assert!(
            (cam.distance - 240.0).abs() < 1e-3,
            "focus_point should not crop 240 Å part focus to 120 Å, got {}",
            cam.distance
        );
        assert!(cam.visible_vertical_span() > 180.0);
    }
}

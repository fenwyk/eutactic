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
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.65,
            pitch: 0.42,
            distance: 78.0,
            fov_y: 42.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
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
        let near = (self.distance * 0.01).clamp(0.1, 2.0);
        let far = (self.distance * 16.0).max(1_000.0);
        Mat4::perspective_rh(self.fov_y, aspect.max(0.1), near, far)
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

    /// Zooms smoothly by a normalized logical-pixel scroll delta (`> 0` zooms in).
    ///
    /// Expects `lumina::ScrollEvent::scroll_up_amount()`, where macOS trackpad frames emit
    /// small continuous pixel deltas (`~2–12 px`, ~1–5% zoom per frame) and a discrete mouse
    /// wheel notch emits `~32 px` (~12% zoom).
    pub fn zoom(&mut self, scroll_up_px: f32) {
        let factor = (-scroll_up_px * 0.004).exp().clamp(0.78, 1.28);
        self.distance = (self.distance * factor).clamp(4.0, 2_500.0);
    }

    /// Zooms smoothly by a native trackpad pinch magnification delta (`> 0` zooms in).
    pub fn zoom_pinch(&mut self, magnify_delta: f32) {
        let factor = (-magnify_delta).exp().clamp(0.75, 1.35);
        self.distance = (self.distance * factor).clamp(4.0, 2_500.0);
    }

    /// Frames an assembly bounding box cleanly inside the viewport.
    pub fn fit_bounds(&mut self, bounds: Aabb) {
        let center = bounds.center();
        let size = bounds.size();
        let radius = (size.length() * 0.5).max(5.0);
        self.target = Vec3::new(center.x as f32, center.y as f32, center.z as f32);
        self.distance = ((radius as f32) / (self.fov_y * 0.5).sin() * 1.15).clamp(12.0, 1_500.0);
        self.yaw = 0.68;
        self.pitch = 0.40;
    }

    /// Smoothly focuses a specific 3D point (e.g. a clicked Atomic DRC violation).
    pub fn focus_point(&mut self, pos: [f64; 3], zoom_distance: f32) {
        self.target = Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32);
        self.distance = zoom_distance.clamp(8.0, 120.0);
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
}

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

    /// Zooms smoothly by wheel delta (`> 0` zooms in).
    pub fn zoom(&mut self, delta: f32) {
        let factor = (-delta * 0.08).exp().clamp(0.75, 1.35);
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
}

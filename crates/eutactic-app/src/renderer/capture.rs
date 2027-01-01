//! Path-tracer scene export and offscreen RGBA/PNG frame capture for [`AtomicRenderer`].

use std::sync::Arc;

use glam::Vec3;

use crate::camera::OrbitCamera;

#[cfg(not(target_arch = "wasm32"))]
use super::encode_rgba8_png;
use super::{
    AtomicRenderer, RenderStyle, ViewportSettings, WORLD_OVERLAY_PART, compute_cutaway_clip_bounds,
    create_targets,
};

impl AtomicRenderer {
    /// Builds a tightly bounded world-space 3D spatial grid snapshot of the active scene
    /// (respecting live part transforms, cutaways, hidden parts, and render style) for the
    /// progressive WGSL studio path tracer.
    #[must_use]
    pub fn build_pathtrace_scene(
        &self,
        settings: ViewportSettings,
    ) -> crate::pathtracer::PathTraceScene {
        let near_plane = self.camera.near_plane();
        let (cmin, cmax) = compute_cutaway_clip_bounds(self.scene_bounds, settings, near_plane);
        let cutaway_active = cmin[3] > 0.5;
        let is_space_fill = settings.render_style == RenderStyle::SpaceFilling;
        let roughness = if is_space_fill { 0.30_f32 } else { 0.18_f32 };

        let mut spheres =
            Vec::with_capacity(self.cached_gpu_atoms.len() + self.cached_fluid_atoms.len());
        for atom in self
            .cached_gpu_atoms
            .iter()
            .chain(self.cached_fluid_atoms.iter())
        {
            let r = atom.pos_radius[3];
            if r <= 0.0 {
                continue;
            }
            let raw_p = Vec3::new(atom.pos_radius[0], atom.pos_radius[1], atom.pos_radius[2]);
            let pid = atom.flags[3];
            let world_p = if pid != WORLD_OVERLAY_PART
                && let Some(cols) = self.cached_part_transforms.get(pid as usize)
            {
                glam::Mat4::from_cols_array_2d(cols).transform_point3(raw_p)
            } else {
                raw_p
            };
            let exempt = settings.cut_housing_only && atom.flags[1] != 0;
            if cutaway_active
                && !exempt
                && (world_p.x < cmin[0]
                    || world_p.x > cmax[0]
                    || world_p.y < cmin[1]
                    || world_p.y > cmax[1]
                    || world_p.z < cmin[2]
                    || world_p.z > cmax[2])
            {
                continue;
            }
            let is_interior = atom.flags[2] != 0;
            if is_space_fill
                && atom.flags[0] == 0
                && is_interior
                && (exempt
                    || !cutaway_active
                    || (world_p.x < cmax[0] - 4.0
                        && world_p.y < cmax[1] - 4.0
                        && world_p.z < cmax[2] - 4.0))
            {
                continue;
            }
            spheres.push(crate::pathtracer::RtSphere {
                pos_r: [world_p.x, world_p.y, world_p.z, r],
                color_rough: [
                    crate::pathtracer::srgb_to_linear(atom.color_ao[0]),
                    crate::pathtracer::srgb_to_linear(atom.color_ao[1]),
                    crate::pathtracer::srgb_to_linear(atom.color_ao[2]),
                    roughness,
                ],
            });
        }

        let mut bonds = Vec::new();
        if !is_space_fill {
            bonds.reserve(self.cached_bond_slots.len());
            for (_, _, b) in &self.cached_bond_slots {
                let r = b.a_pos[3];
                if r <= 0.0 || b.part_ids[3] == 1 {
                    continue;
                }
                let pa_raw = Vec3::new(b.a_pos[0], b.a_pos[1], b.a_pos[2]);
                let pb_raw = Vec3::new(b.b_pos[0], b.b_pos[1], b.b_pos[2]);
                let pa = if b.part_ids[0] != WORLD_OVERLAY_PART
                    && let Some(cols) = self.cached_part_transforms.get(b.part_ids[0] as usize)
                {
                    glam::Mat4::from_cols_array_2d(cols).transform_point3(pa_raw)
                } else {
                    pa_raw
                };
                let pb = if b.part_ids[1] != WORLD_OVERLAY_PART
                    && let Some(cols) = self.cached_part_transforms.get(b.part_ids[1] as usize)
                {
                    glam::Mat4::from_cols_array_2d(cols).transform_point3(pb_raw)
                } else {
                    pb_raw
                };
                let mid = (pa + pb) * 0.5;
                let exempt = settings.cut_housing_only && b.color[3] > 0.5;
                if cutaway_active
                    && !exempt
                    && (mid.x < cmin[0]
                        || mid.x > cmax[0]
                        || mid.y < cmin[1]
                        || mid.y > cmax[1]
                        || mid.z < cmin[2]
                        || mid.z > cmax[2])
                {
                    continue;
                }
                bonds.push(crate::pathtracer::RtBond {
                    a_r: [pa.x, pa.y, pa.z, r],
                    b_pad: [pb.x, pb.y, pb.z, 0.0],
                    color_rough: [
                        crate::pathtracer::srgb_to_linear(b.color[0]),
                        crate::pathtracer::srgb_to_linear(b.color[1]),
                        crate::pathtracer::srgb_to_linear(b.color[2]),
                        0.32,
                    ],
                });
            }
        }

        crate::pathtracer::PathTraceScene::build(spheres, bonds)
    }

    /// Builds a [`crate::pathtracer::PathTraceConfig`] matching the active viewport theme backdrop.
    #[must_use]
    pub fn pathtrace_config_for(
        settings: ViewportSettings,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> crate::pathtracer::PathTraceConfig {
        let clear = settings
            .clear_color
            .unwrap_or_else(|| crate::theme::LatticeViewportPalette::clear_color(settings.is_dark));
        crate::pathtracer::PathTraceConfig {
            width,
            height,
            samples_per_pixel,
            samples_per_pass: 4,
            max_bounces: 2,
            is_dark: settings.is_dark,
            backdrop_linear_rgb: [clear.r as f32, clear.g as f32, clear.b as f32],
            floor_enabled: true,
            denoiser: settings.pathtrace_denoiser,
        }
    }

    /// Renders a progressive WGSL path-traced studio still on native desktop GPU, returning
    /// `(width, height, rgba8_bytes)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_studio_still_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let scene = self.build_pathtrace_scene(settings);
        let cam = camera_override.unwrap_or(self.camera);
        let cfg = Self::pathtrace_config_for(settings, width, height, samples_per_pixel);
        let pt = self.pathtracer.get_or_insert_with(|| {
            crate::pathtracer::StudioPathTracer::new(
                Arc::clone(&self.device),
                Arc::clone(&self.queue),
            )
        });
        pt.render_still_rgba(&scene, cam, cfg)
    }

    /// Renders a progressive WGSL path-traced studio still on native desktop GPU and encodes it as PNG.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_studio_still_png(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> Result<Vec<u8>, String> {
        let (w, h, rgba) = self.render_studio_still_rgba(
            settings,
            camera_override,
            width,
            height,
            samples_per_pixel,
        )?;
        encode_rgba8_png(w, h, &rgba)
    }

    /// Renders a single offscreen frame (optionally from an overridden camera viewpoint) at the
    /// active viewport resolution and reads back raw RGBA8 pixels `(width, height, rgba)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        self.capture_view_rgba_sized(settings, camera_override, None)
    }

    /// Renders a single offscreen frame at an optional target `(width, height)` without disturbing
    /// the live `foreign_viewport` texture handle, reading back raw RGBA8 pixels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_rgba_sized(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        target_size: Option<(u32, u32)>,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (staging, width, height, padded_bpr, unpadded_bpr) =
            self.stage_capture_view_rgba(settings, camera_override, target_size)?;

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "GPU readback channel closed unexpectedly.".to_string())?
            .map_err(|e| format!("GPU readback map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("GPU readback range failed: {e}"))?;
        let mut rgba = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..(height as usize) {
            let start = row * (padded_bpr as usize);
            let end = start + (unpadded_bpr as usize);
            if let Some(row_bytes) = mapped.get(start..end) {
                rgba.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok((width, height, rgba))
    }

    /// Prepares an offscreen render + staging readback buffer for `Studio` / `Interactive` capture
    /// (shared by native synchronous and `wasm32` async readback paths).
    pub fn stage_capture_view_rgba(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
        target_size: Option<(u32, u32)>,
    ) -> Result<(wgpu::Buffer, u32, u32, u32, u32), String> {
        let (width, height) = match target_size {
            Some((w, h)) => (w.clamp(64, 3840), h.clamp(64, 2160)),
            None => (self.width, self.height),
        };
        if width == 0 || height == 0 {
            return Err("Viewport has zero size; cannot capture snapshot.".to_string());
        }

        let use_custom = width != self.width || height != self.height;
        if use_custom {
            let needs_new = self
                .capture_target
                .as_ref()
                .is_none_or(|(cw, ch, _, _, _)| *cw != width || *ch != height);
            if needs_new {
                let (ct, cv, dv) = create_targets(&self.device, width, height);
                self.capture_target = Some((width, height, ct, cv, dv));
            }
        }

        let saved_cam = self.camera;
        if let Some(cam) = camera_override {
            self.camera = cam;
        }
        let mut capture_settings = settings;
        capture_settings.highlighted_part = None;
        let render_cmd = if use_custom && let Some((_, _, _, ref cv, ref dv)) = self.capture_target
        {
            self.render_to_views(capture_settings, width, height, cv, dv)
        } else {
            self.render_to_views(
                capture_settings,
                width,
                height,
                &self.color_view,
                &self.depth_view,
            )
        };
        self.camera = saved_cam;
        // Uniform buffer was updated for capture aspect/camera; ensure live viewport re-renders next frame.
        self.last_render_key = None;

        let unpadded_bpr = width
            .checked_mul(4)
            .ok_or_else(|| "PNG row stride overflow.".to_string())?;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = u64::from(padded_bpr) * u64::from(height);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eutactic-png-readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let src_tex = if use_custom && let Some((_, _, ref ct, _, _)) = self.capture_target {
            ct
        } else {
            &self.color_texture
        };

        let mut copy_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eutactic-png-copy-encoder"),
            });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit([render_cmd, copy_enc.finish()]);
        Ok((staging, width, height, padded_bpr, unpadded_bpr))
    }

    /// Asynchronously reads back a staged `Studio` / `Interactive` frame on `wasm32` WebGPU.
    #[cfg(target_arch = "wasm32")]
    pub async fn readback_staged_rgba_async(
        device: Arc<wgpu::Device>,
        staging: wgpu::Buffer,
        width: u32,
        height: u32,
        padded_bpr: u32,
        unpadded_bpr: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        use std::cell::RefCell;
        use std::future::Future;
        use std::pin::Pin;
        use std::rc::Rc;
        use std::task::{Context, Poll, Waker};

        type Slot = Rc<RefCell<(Option<Result<(), wgpu::BufferAsyncError>>, Option<Waker>)>>;
        struct MapFuture(Slot);
        impl Future for MapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                let mut slot = self.0.borrow_mut();
                if let Some(res) = slot.0.take() {
                    Poll::Ready(res)
                } else {
                    slot.1 = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        let slice = staging.slice(..);
        let slot: Slot = Rc::new(RefCell::new((None, None)));
        let cb_slot = Rc::clone(&slot);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut s = cb_slot.borrow_mut();
            s.0 = Some(res);
            if let Some(waker) = s.1.take() {
                waker.wake();
            }
        });
        let _ = device.poll(wgpu::PollType::Poll);
        MapFuture(slot)
            .await
            .map_err(|e| format!("WebGPU readback map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("WebGPU readback range failed: {e}"))?;
        let mut rgba = Vec::with_capacity((unpadded_bpr as usize) * (height as usize));
        for row in 0..(height as usize) {
            let start = row * (padded_bpr as usize);
            let end = start + (unpadded_bpr as usize);
            if let Some(row_bytes) = mapped.get(start..end) {
                rgba.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok((width, height, rgba))
    }

    /// Renders a single offscreen frame (optionally from an overridden camera viewpoint) and reads
    /// back the GPU color target as a spec-compliant RGBA8 PNG byte buffer for Engineering Review Packages.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_view_png(
        &mut self,
        settings: ViewportSettings,
        camera_override: Option<OrbitCamera>,
    ) -> Result<Vec<u8>, String> {
        let (width, height, rgba) = self.capture_view_rgba(settings, camera_override)?;
        encode_rgba8_png(width, height, &rgba)
    }
}

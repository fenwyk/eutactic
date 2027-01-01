//! Smooth multi-keyframe 3D **Camera Rail** interpolation (centripetal Catmull–Rom, per-segment
//! cubic ease, and linear) in shortest-arc unwrapped yaw and log-distance space, plus the compact
//! keyframe timeline UI embedded inside the `F9` Studio Still & Video Capture modal.

use std::cell::RefCell;
use std::f32::consts::{PI, TAU};
use std::rc::Rc;

use eutactic_cad::{CameraKeyframe, CameraRail, CameraRailInterpolation};
use glam::Vec3;
use lumina::{AlignItems, CursorStyle, Overflow, Radius, Role, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{hstack, label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, icon, icon_button, interactive_surface, scroll_view,
    segmented_control_controlled, slider, toggle, with_control_size,
};

use crate::camera::OrbitCamera;
use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Unwraps consecutive yaw angles along the shortest signed arc (`(-π, π]`) so rotating from
/// `+170°` to `-170°` glides smoothly across `20°` instead of spinning `340°` the wrong way.
#[must_use]
pub fn unwrap_yaws(keyframes: &[CameraKeyframe], closed_loop: bool) -> Vec<f32> {
    let n = keyframes.len();
    if n == 0 {
        return Vec::new();
    }
    let mut yaws = Vec::with_capacity(n + usize::from(closed_loop));
    let mut cur = keyframes[0].yaw;
    yaws.push(cur);
    for kf in keyframes.iter().skip(1) {
        let d = (kf.yaw - cur + PI).rem_euclid(TAU) - PI;
        cur += d;
        yaws.push(cur);
    }
    if closed_loop && n >= 2 {
        let d = (keyframes[0].yaw - cur + PI).rem_euclid(TAU) - PI;
        yaws.push(cur + d);
    }
    yaws
}

#[derive(Debug, Clone, Copy)]
struct PoseVec6([f32; 6]);

impl PoseVec6 {
    fn from_keyframe(kf: &CameraKeyframe, unwrapped_yaw: f32) -> Self {
        let dist = kf.distance.max(OrbitCamera::MIN_DISTANCE);
        Self([
            kf.target[0],
            kf.target[1],
            kf.target[2],
            unwrapped_yaw,
            kf.pitch.clamp(-1.52, 1.52),
            dist.ln(),
        ])
    }

    fn dist_metric(self, other: Self) -> f32 {
        // Normalize angular/log-zoom terms into comparable visual-displacement units (~10 Å/rad).
        let dx = self.0[0] - other.0[0];
        let dy = self.0[1] - other.0[1];
        let dz = self.0[2] - other.0[2];
        let dyaw = (self.0[3] - other.0[3]) * 12.0;
        let dpitch = (self.0[4] - other.0[4]) * 12.0;
        let dln = (self.0[5] - other.0[5]) * 14.0;
        (dx * dx + dy * dy + dz * dz + dyaw * dyaw + dpitch * dpitch + dln * dln)
            .sqrt()
            .max(1e-4)
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        let mut out = [0.0_f32; 6];
        for i in 0..6 {
            out[i] = self.0[i] + (other.0[i] - self.0[i]) * t;
        }
        Self(out)
    }

    fn reflect_phantom(endpoint: Self, neighbor: Self) -> Self {
        let mut out = [0.0_f32; 6];
        for i in 0..6 {
            out[i] = 2.0 * endpoint.0[i] - neighbor.0[i];
        }
        Self(out)
    }

    fn to_camera(self, base: OrbitCamera) -> OrbitCamera {
        let mut cam = base;
        if self.0.iter().all(|v| v.is_finite()) {
            cam.target = Vec3::new(self.0[0], self.0[1], self.0[2]);
            cam.yaw = self.0[3];
            cam.pitch = self.0[4].clamp(-1.52, 1.52);
            cam.distance = base.clamp_distance(self.0[5].exp());
        }
        cam
    }
}

/// Centripetal Catmull–Rom (`α = 0.5`) evaluation between `p1` (`t = 0`) and `p2` (`t = 1`).
fn centripetal_catmull_rom(
    p0: PoseVec6,
    p1: PoseVec6,
    p2: PoseVec6,
    p3: PoseVec6,
    u: f32,
) -> PoseVec6 {
    let t0 = 0.0_f32;
    let t1 = t0 + p0.dist_metric(p1).sqrt();
    let t2 = t1 + p1.dist_metric(p2).sqrt();
    let t3 = t2 + p2.dist_metric(p3).sqrt();
    let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

    let interp = |a: PoseVec6, b: PoseVec6, ta: f32, tb: f32| -> PoseVec6 {
        let denom = (tb - ta).max(1e-5);
        a.lerp(b, (t - ta) / denom)
    };
    let a1 = interp(p0, p1, t0, t1);
    let a2 = interp(p1, p2, t1, t2);
    let a3 = interp(p2, p3, t2, t3);
    let b1 = interp(a1, a2, t0, t2);
    let b2 = interp(a2, a3, t1, t3);
    interp(b1, b2, t1, t2)
}

fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Evaluates `rail` at normalized progress `u ∈ [0.0, 1.0]`, preserving `base_cam`'s FOV and
/// `scene_radius`.
#[must_use]
pub fn evaluate_camera_rail(rail: &CameraRail, base_cam: OrbitCamera, u: f32) -> OrbitCamera {
    let n = rail.keyframes.len();
    if n == 0 {
        return base_cam;
    }
    if n == 1 {
        return PoseVec6::from_keyframe(&rail.keyframes[0], rail.keyframes[0].yaw)
            .to_camera(base_cam);
    }

    let u_clamped = if rail.closed_loop {
        u.rem_euclid(1.0)
    } else {
        let raw = u.clamp(0.0, 1.0);
        if rail.ease_ends && rail.interpolation == CameraRailInterpolation::CatmullRom {
            // Subtle S-curve ramp at start/end of open spline without losing mid-rail fluidity.
            let eased = smoothstep(raw);
            raw * 0.55 + eased * 0.45
        } else {
            raw
        }
    };

    let seg_count = if rail.closed_loop { n } else { n - 1 };
    let mut weights: Vec<f32> = Vec::with_capacity(seg_count);
    let mut total_w = 0.0_f32;
    for kf in rail.keyframes.iter().take(seg_count) {
        let w = kf.duration_weight.clamp(0.05, 100.0);
        weights.push(w);
        total_w += w;
    }
    let target_w = u_clamped * total_w;
    let mut seg = seg_count - 1;
    let mut local_t = 1.0_f32;
    let mut acc = 0.0_f32;
    for (s, &w) in weights.iter().enumerate() {
        let next_acc = acc + w;
        if target_w <= next_acc || s + 1 == seg_count {
            seg = s;
            local_t = ((target_w - acc) / w.max(1e-6)).clamp(0.0, 1.0);
            break;
        }
        acc = next_acc;
    }

    let yaws = unwrap_yaws(&rail.keyframes, rail.closed_loop);
    let pts: Vec<PoseVec6> = if rail.closed_loop {
        let mut v: Vec<PoseVec6> = rail
            .keyframes
            .iter()
            .enumerate()
            .map(|(i, kf)| PoseVec6::from_keyframe(kf, yaws[i]))
            .collect();
        v.push(PoseVec6::from_keyframe(&rail.keyframes[0], yaws[n]));
        v
    } else {
        rail.keyframes
            .iter()
            .enumerate()
            .map(|(i, kf)| PoseVec6::from_keyframe(kf, yaws[i]))
            .collect()
    };

    let p1 = pts[seg];
    let p2 = pts[seg + 1];

    let pose = match rail.interpolation {
        CameraRailInterpolation::Linear => p1.lerp(p2, local_t),
        CameraRailInterpolation::EaseInOut => p1.lerp(p2, smoothstep(local_t)),
        CameraRailInterpolation::CatmullRom => {
            let yaw_period = if rail.closed_loop {
                yaws[n] - yaws[0]
            } else {
                0.0
            };
            let p0 = if seg > 0 {
                pts[seg - 1]
            } else if rail.closed_loop {
                let mut prev = pts[n - 1];
                prev.0[3] -= yaw_period;
                prev
            } else {
                PoseVec6::reflect_phantom(p1, p2)
            };
            let p3 = if seg + 2 < pts.len() {
                pts[seg + 2]
            } else if rail.closed_loop {
                let mut next = pts[1];
                next.0[3] += yaw_period;
                next
            } else {
                PoseVec6::reflect_phantom(p2, p1)
            };
            centripetal_catmull_rom(p0, p1, p2, p3, local_t)
        }
    };

    pose.to_camera(base_cam)
}

/// Evaluates `rail` for discrete capture frame `frame_idx` out of `total_frames`.
/// Open paths span `[0.0, 1.0]` inclusively; closed loops span `[0.0, (N-1)/N]` for seamless looping.
#[must_use]
pub fn evaluate_camera_rail_frame(
    rail: &CameraRail,
    base_cam: OrbitCamera,
    frame_idx: u32,
    total_frames: u32,
) -> OrbitCamera {
    let denom = if rail.closed_loop {
        total_frames.max(1) as f32
    } else {
        total_frames.saturating_sub(1).max(1) as f32
    };
    let u = (frame_idx as f32) / denom;
    evaluate_camera_rail(rail, base_cam, u)
}

/// Loads a [`CameraRail`] from a UTF-8 JSON file on disk (used by headless CLI `--camera-rail`).
#[cfg(not(target_arch = "wasm32"))]
pub fn load_camera_rail_file(path: &std::path::Path) -> Result<CameraRail, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed reading camera rail '{}': {e}", path.display()))?;
    let rail = CameraRail::from_json_str(&text)
        .map_err(|e| format!("Invalid camera rail JSON '{}': {e}", path.display()))?;
    if !rail.is_ready() {
        return Err(format!(
            "Camera rail '{}' must contain at least 2 keyframes (found {}).",
            path.display(),
            rail.keyframes.len()
        ));
    }
    Ok(rail)
}

/// Builds the compact inline **Keyframed Camera Rail** editor inside the `F9` Studio Capture modal.
pub fn build_camera_rail_section(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    is_busy: bool,
) -> View {
    component(
        "studio-camera-rail-section",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _hud = ui.hud_rev.get();
            let _dark = ui.dark_mode.get();

            let (keyframes, interp, closed_loop, preview_playing, bookmark_count, length_unit) = {
                let st = state.borrow();
                (
                    st.camera_rail.keyframes.clone(),
                    st.camera_rail.interpolation,
                    st.camera_rail.closed_loop,
                    st.camera_rail_preview_playing,
                    st.camera_bookmarks.len(),
                    st.length_unit,
                )
            };
            let is_ready = keyframes.len() >= 2;
            let tc = ThemeContext::current_theme().colors().clone();
            let preview_pct =
                (ui.studio_rail_preview_u.get().clamp(0.0, 1.0) * 100.0).round() as u32;

            with_control_size(ControlSize::Small, || {
                let mut rows: Vec<View> = Vec::new();

                // Row 1: Quick keyframe capture, bookmark import, live preview & clear.
                rows.push(
                    hstack([
                        Tooltip::new("Capture the current 3D viewport camera angle as the next keyframe on the rail.")
                            .trigger(
                                button("Add Keyframe")
                                    .variant(ButtonVariant::Secondary)
                                    .icon(icons::CAMERA)
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        let name = state.borrow_mut().add_camera_rail_keyframe(None);
                                        ui.studio_motion_select.selected_signal().set(Some(1));
                                        let _ = ui.toasts.success(format!("Added camera keyframe '{name}'."));
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("studio-rail-add-btn")
                                    .no_shrink(),
                            )
                            .build(),
                        Tooltip::new(if bookmark_count > 0 {
                            format!("Append all {bookmark_count} saved Inspector Camera Views into this camera rail.")
                        } else {
                            "Save viewpoints in the Inspector Camera Views section to import them here.".to_string()
                        })
                        .trigger(
                            button("From Views")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::FIT_VIEW)
                                .disabled(is_busy || bookmark_count == 0)
                                .on_click(clone!([state, ui], move || {
                                    let imported = state.borrow_mut().import_bookmarks_into_camera_rail();
                                    if imported > 0 {
                                        ui.studio_motion_select.selected_signal().set(Some(1));
                                        let noun = if imported == 1 { "view" } else { "views" };
                                        let _ = ui.toasts.success(format!(
                                            "Imported {imported} saved camera {noun} into the rail."
                                        ));
                                        ui.bump_scene();
                                    }
                                }))
                                .build()
                                .key("studio-rail-import-views-btn")
                                .no_shrink(),
                        )
                        .build(),
                        Tooltip::new(if is_ready {
                            "Play or stop a live 3D camera flythrough along the authored rail."
                        } else {
                            "Add at least 2 keyframes to preview the camera rail."
                        })
                        .trigger(
                            button(if preview_playing { "Stop" } else { "Preview" })
                                .variant(if preview_playing {
                                    ButtonVariant::Secondary
                                } else {
                                    ButtonVariant::Ghost
                                })
                                .icon(if preview_playing {
                                    icons::PAUSE
                                } else {
                                    icons::PLAY
                                })
                                .active(preview_playing)
                                .disabled(!is_ready || is_busy)
                                .on_click(clone!([state, ui], move || {
                                    let started = state.borrow_mut().toggle_camera_rail_preview();
                                    if started {
                                        ui.studio_rail_preview_u.set(0.0);
                                    }
                                    ui.bump_scene();
                                    ui.bump_hud();
                                }))
                                .build()
                                .key("studio-rail-preview-btn")
                                .no_shrink(),
                        )
                        .build(),
                        View::new().with_style(|s| s.flex_grow(1.0)),
                        Tooltip::new("Remove all keyframes from the camera rail.")
                            .trigger(
                                icon_button(icons::TRASH, "Clear camera rail")
                                    .disabled(keyframes.is_empty() || is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        state.borrow_mut().clear_camera_rail();
                                        ui.studio_rail_preview_u.set(0.0);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("studio-rail-clear-btn")
                                    .no_shrink(),
                            )
                            .build(),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );

                // Row 2: Curve interpolation selector + Closed loop toggle.
                ui.studio_rail_loop_toggle.set(closed_loop);
                rows.push(
                    hstack([
                        segmented_control_controlled(
                            &["Smooth Spline", "Ease Each", "Linear"],
                            Some(interp.to_index()),
                            clone!([state, ui], move |idx| {
                                state.borrow_mut().camera_rail.interpolation =
                                    CameraRailInterpolation::from_index(idx);
                                ui.bump_scene();
                            }),
                        )
                        .key("studio-rail-interp-select")
                        .label("Camera path interpolation")
                        .build()
                        .no_shrink(),
                        View::new().with_style(|s| s.flex_grow(1.0)),
                        Tooltip::new("Smoothly connect the last keyframe back to the first keyframe for seamless looping clips.")
                            .trigger(
                                hstack([
                                    label("Loop").caption().secondary().build().no_shrink(),
                                    toggle(&ui.studio_rail_loop_toggle, "")
                                        .a11y_label("Closed camera loop")
                                        .on_change(clone!([state, ui], move |v| {
                                            state.borrow_mut().camera_rail.closed_loop = v;
                                            ui.bump_scene();
                                        }))
                                        .build()
                                        .key("studio-rail-loop-toggle"),
                                ])
                                .gap(Space::Xs)
                                .align(AlignItems::Center)
                                .build()
                                .no_shrink(),
                            )
                            .build(),
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );

                // Row 3: Live preview scrubber when >= 2 keyframes exist.
                if is_ready {
                    rows.push(
                        hstack([
                            label("Scrub").caption().secondary().build().no_shrink(),
                            slider(&ui.studio_rail_preview_u)
                                .key("studio-rail-scrub-slider")
                                .label("Camera rail preview progress")
                                .range(0.0, 1.0)
                                .step(0.01)
                                .on_change(clone!([state, ui], move |val| {
                                    state.borrow_mut().scrub_camera_rail(val);
                                    ui.bump_hud();
                                }))
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(80.0)),
                            label(format!("{preview_pct:3}%"))
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .secondary()
                                .build()
                                .no_shrink(),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .fill_width(),
                    );
                }

                // Row 4: Keyframe list or plain-language empty guidance.
                if keyframes.is_empty() {
                    rows.push(
                        label(
                            "Orbit or zoom the 3D view and click Add Keyframe (at least 2 keyframes), or import saved Camera Views.",
                        )
                        .caption()
                        .tertiary()
                        .wrap()
                        .build()
                        .key("studio-rail-empty-hint")
                        .fill_width(),
                    );
                } else {
                    let count = keyframes.len();
                    let kf_rows: Vec<View> = keyframes
                        .into_iter()
                        .enumerate()
                        .map(|(idx, kf)| {
                            let yaw_deg = kf.yaw.to_degrees().rem_euclid(360.0);
                            let pitch_deg = kf.pitch.to_degrees();
                            let dist_str = length_unit.format_angstrom(f64::from(kf.distance));
                            let summary = format!(
                                "{}. {}  ·  {:.0}° / {:+.0}°  ·  {}",
                                idx + 1,
                                kf.name,
                                yaw_deg,
                                pitch_deg,
                                dist_str
                            );
                            let jump_name = kf.name.clone();
                            let icon_sz = crate::theme::scaled_px(13.0);
                            let jump_row =
                                Tooltip::new(format!("Jump live 3D camera to '{}'", kf.name))
                                    .trigger(
                                        interactive_surface(
                                            hstack([
                                                icon(icons::FIT_VIEW)
                                                    .size(icon_sz)
                                                    .color(tc.text_secondary)
                                                    .build()
                                                    .no_shrink(),
                                                label(summary)
                                                    .caption()
                                                    .monospace()
                                                    .tabular_nums()
                                                    .build()
                                                    .with_style(|s| {
                                                        s.flex_grow(1.0).min_width(0.0)
                                                    }),
                                            ])
                                            .gap(Space::Xs)
                                            .align(AlignItems::Center)
                                            .padding_edges(
                                                Space::Xs,
                                                Space::Sm,
                                                Space::Xs,
                                                Space::Sm,
                                            )
                                            .build()
                                            .fill_width(),
                                        )
                                        .key(format!("studio-rail-kf-jump-{idx}"))
                                        .role(Role::Button)
                                        .label(format!("Jump to camera keyframe {}", kf.name))
                                        .on_click(clone!([state, ui, jump_name], move || {
                                            if state.borrow_mut().jump_to_camera_rail_keyframe(idx)
                                            {
                                                let _ = ui.toasts.info(format!(
                                                    "Jumped to keyframe '{jump_name}'."
                                                ));
                                                ui.bump_scene();
                                            }
                                        }))
                                        .build()
                                        .with_style(|s| {
                                            s.flex_grow(1.0)
                                                .min_width(0.0)
                                                .corner_radius(Radius::Sm)
                                                .cursor(CursorStyle::Pointer)
                                        }),
                                    )
                                    .build()
                                    .with_style(|s| s.flex_grow(1.0).min_width(0.0));
                            hstack([
                                jump_row,
                                Tooltip::new(
                                    "Overwrite this keyframe with the current 3D viewport camera",
                                )
                                .trigger(
                                    icon_button(icons::CAMERA, "Update keyframe to current view")
                                        .disabled(is_busy)
                                        .on_click(clone!([state, ui], move || {
                                            if state.borrow_mut().update_camera_rail_keyframe(idx) {
                                                let _ = ui.toasts.info(format!(
                                                    "Updated keyframe {} to current view.",
                                                    idx + 1
                                                ));
                                                ui.bump_scene();
                                            }
                                        }))
                                        .build()
                                        .key(format!("studio-rail-kf-update-{idx}"))
                                        .no_shrink(),
                                )
                                .build(),
                                icon_button(icons::ARROW_UP, "Move keyframe earlier")
                                    .disabled(idx == 0 || is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        if state.borrow_mut().move_camera_rail_keyframe(idx, -1) {
                                            ui.bump_scene();
                                        }
                                    }))
                                    .build()
                                    .key(format!("studio-rail-kf-up-{idx}"))
                                    .no_shrink(),
                                icon_button(icons::ARROW_DOWN, "Move keyframe later")
                                    .disabled(idx + 1 >= count || is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        if state.borrow_mut().move_camera_rail_keyframe(idx, 1) {
                                            ui.bump_scene();
                                        }
                                    }))
                                    .build()
                                    .key(format!("studio-rail-kf-down-{idx}"))
                                    .no_shrink(),
                                icon_button(icons::CLOSE, "Remove keyframe")
                                    .disabled(is_busy)
                                    .on_click(clone!([state, ui], move || {
                                        if state.borrow_mut().remove_camera_rail_keyframe(idx) {
                                            ui.bump_scene();
                                        }
                                    }))
                                    .build()
                                    .key(format!("studio-rail-kf-del-{idx}"))
                                    .no_shrink(),
                            ])
                            .gap(Space::Px(2.0))
                            .align(AlignItems::Center)
                            .build()
                            .fill_width()
                        })
                        .collect();

                    let list_h = crate::theme::scaled_px(188.0);
                    rows.push(
                        View::new()
                            .with_style(move |s| {
                                s.height(list_h)
                                    .width_percent(100.0)
                                    .overflow(Overflow::Hidden)
                            })
                            .child(
                                scroll_view(
                                    vstack(kf_rows).gap(Space::Px(2.0)).build().fill_width(),
                                )
                                .controller(&ui.studio_rail_scroll)
                                .key_prefix("studio-rail-keyframe-scroll")
                                .fill()
                                .build(),
                            ),
                    );
                    if count == 1 {
                        rows.push(
                            label(
                                "Add at least 1 more keyframe to interpolate a smooth camera path.",
                            )
                            .caption()
                            .tertiary()
                            .build()
                            .key("studio-rail-need-two-hint"),
                        );
                    }
                }

                vstack(rows)
                    .gap(Space::Xs)
                    .padding(Space::Sm)
                    .build()
                    .key("studio-camera-rail-card")
                    .fill_width()
                    .with_style(move |s| {
                        s.background(tc.surface_elevated.with_alpha(0.65))
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    })
            })
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kf(name: &str, target: [f32; 3], yaw_deg: f32, pitch_deg: f32, dist: f32) -> CameraKeyframe {
        CameraKeyframe {
            name: name.to_string(),
            target,
            yaw: yaw_deg.to_radians(),
            pitch: pitch_deg.to_radians(),
            distance: dist,
            duration_weight: 1.0,
        }
    }

    #[test]
    fn rail_preserves_exact_endpoints_and_shortest_arc_yaw_wrap() {
        let rail = CameraRail {
            keyframes: vec![
                kf("Start", [0.0, 0.0, 0.0], 170.0, 20.0, 100.0),
                kf("Mid", [4.0, 0.0, 2.0], -170.0, 10.0, 25.0),
                kf("End", [8.0, 2.0, -2.0], -150.0, 30.0, 50.0),
            ],
            interpolation: CameraRailInterpolation::CatmullRom,
            closed_loop: false,
            ease_ends: true,
        };
        let base = OrbitCamera::default();
        let c0 = evaluate_camera_rail(&rail, base, 0.0);
        let c1 = evaluate_camera_rail(&rail, base, 1.0);
        assert!((c0.target - Vec3::ZERO).length() < 1e-4);
        assert!((c0.distance - 100.0).abs() < 1e-3);
        assert!((c1.target - Vec3::new(8.0, 2.0, -2.0)).length() < 1e-4);
        assert!((c1.distance - 50.0).abs() < 1e-3);

        // Halfway between +170° and -170° must pass through ~+180° (π), NOT 0°!
        let c_qtr = evaluate_camera_rail(&rail, base, 0.25);
        let yaw_deg = c_qtr.yaw.to_degrees().rem_euclid(360.0);
        assert!(
            (170.0..=192.0).contains(&yaw_deg),
            "expected shortest-arc yaw near 180°, got {yaw_deg}°"
        );
    }

    #[test]
    fn log_distance_zoom_is_geometrically_centered() {
        let rail = CameraRail {
            keyframes: vec![
                kf("Wide", [0.0, 0.0, 0.0], 0.0, 0.0, 160.0),
                kf("Close", [0.0, 0.0, 0.0], 0.0, 0.0, 10.0),
            ],
            interpolation: CameraRailInterpolation::Linear,
            closed_loop: false,
            ease_ends: false,
        };
        let mid = evaluate_camera_rail(&rail, OrbitCamera::default(), 0.5);
        // Geometric mean of 160 and 10 is 40.0 Å (constant perceived zoom velocity).
        assert!(
            (mid.distance - 40.0).abs() < 1e-2,
            "expected geometric midpoint 40.0 Å, got {}",
            mid.distance
        );
    }

    #[test]
    fn closed_loop_rail_wraps_continuously_back_to_start() {
        let rail = CameraRail {
            keyframes: vec![
                kf("A", [0.0, 0.0, 0.0], 0.0, 20.0, 80.0),
                kf("B", [5.0, 0.0, 0.0], 120.0, 35.0, 50.0),
                kf("C", [0.0, 5.0, 0.0], 240.0, 15.0, 65.0),
            ],
            interpolation: CameraRailInterpolation::CatmullRom,
            closed_loop: true,
            ease_ends: false,
        };
        let base = OrbitCamera::default();
        let c_start = evaluate_camera_rail(&rail, base, 0.0);
        let c_almost_end = evaluate_camera_rail(&rail, base, 0.999);
        assert!((c_start.target - c_almost_end.target).length() < 0.2);
        assert!((c_start.distance - c_almost_end.distance).abs() < 1.0);
    }
}

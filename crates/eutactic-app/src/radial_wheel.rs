//! Low-friction **Radial Tool Wheel** overlay for Simple (Beginner) Mode (and on-demand via
//! Command Palette / shortcut in Design Mode).
//!
//! Styled in the Lattice optical-bench design language: an orbital 8-spoke compass ring around a
//! central Orbit/Pick hub so users can switch between Freehand Draw, Box Fill, Sculpt, Relax,
//! 300 K MD, Move, Select, and Rotate right under the cursor without hunting through sidebars.

use std::cell::RefCell;
use std::f32::consts::TAU;
use std::rc::Rc;

use lumina::{AlignItems, JustifyContent, Position, Radius, Role, Space, View, clone};
use lumina_ui::ActionId;
use lumina_ui::component;
use lumina_ui::layout::{label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{IconSource, icon, interactive_surface};

use crate::icons;
use crate::keybindings;
use crate::renderer::TransformGizmoMode;
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi};

/// Closed set of actions arranged around the 8-spoke radial tool wheel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialToolId {
    /// Freehand atom & bond drawing (`A`).
    Draw,
    /// Interactive 3D Box / Cylinder / Sphere crystal fill (`B`).
    BoxFill,
    /// Bounded live-FIRE atomic sculpting (`S`).
    Sculpt,
    /// Run GPU/CPU FIRE geometry relaxation (`F`).
    Relax,
    /// Run 300 K room-temperature thermal molecular dynamics (`M`).
    ThermalMd,
    /// 3D Move Part transform gizmo (`W`).
    Move,
    /// 2D marquee box atom selection (`Q`).
    Select,
    /// 3D Rotate Part transform gizmo (`E`).
    Rotate,
}

/// Static descriptor for one spoke on the radial wheel.
#[derive(Debug, Clone, Copy)]
pub struct RadialSpokeSpec {
    /// Tool action identifier.
    pub id: RadialToolId,
    /// Concise plain-language spoke caption.
    pub title: &'static str,
    /// Descriptive tooltip explanation.
    pub hint: &'static str,
    /// Lucide-style vector SVG icon.
    pub icon: IconSource,
    /// Associated remappable shortcut action for live tooltip hints.
    pub action: ActionId,
}

/// Ordered clockwise starting at North (12 o'clock).
pub const RADIAL_SPOKES: [RadialSpokeSpec; 8] = [
    RadialSpokeSpec {
        id: RadialToolId::Draw,
        title: "Draw",
        hint: "Freehand draw atoms and covalent bonds",
        icon: icons::PENCIL_DRAW,
        action: keybindings::TOOL_DRAW,
    },
    RadialSpokeSpec {
        id: RadialToolId::BoxFill,
        title: "Box Fill",
        hint: "Block out and fill a 3D crystal box, cylinder, or sphere",
        icon: icons::BOX_SHAPE,
        action: keybindings::TOOL_SHAPE_FILL,
    },
    RadialSpokeSpec {
        id: RadialToolId::Sculpt,
        title: "Sculpt",
        hint: "Drag atoms interactively with live local energy relaxation",
        icon: icons::SCULPT,
        action: keybindings::TOOL_SCULPT,
    },
    RadialSpokeSpec {
        id: RadialToolId::Relax,
        title: "Relax",
        hint: "Minimize atomic strain energy with GPU FIRE relaxation",
        icon: icons::RELAX,
        action: keybindings::PHYSICS_RELAX,
    },
    RadialSpokeSpec {
        id: RadialToolId::ThermalMd,
        title: "300 K MD",
        hint: "Run room-temperature thermal molecular dynamics",
        icon: icons::THERMOMETER,
        action: keybindings::PHYSICS_THERMAL_MD,
    },
    RadialSpokeSpec {
        id: RadialToolId::Move,
        title: "Move",
        hint: "Translate the selected part along 3D axes",
        icon: icons::AXIS,
        action: keybindings::TOOL_MOVE,
    },
    RadialSpokeSpec {
        id: RadialToolId::Select,
        title: "Select",
        hint: "Drag a 2D marquee box to select or copy atom clusters",
        icon: icons::MARQUEE_SELECT,
        action: keybindings::TOOL_BOX_SELECT,
    },
    RadialSpokeSpec {
        id: RadialToolId::Rotate,
        title: "Rotate",
        hint: "Rotate the selected part around its local axes",
        icon: icons::ROTATE_CW,
        action: keybindings::TOOL_ROTATE,
    },
];

/// Scaled radial layout geometry (in logical pixels) shared between the UI builder and layout tests.
#[derive(Debug, Clone, Copy)]
pub struct RadialWheelMetrics {
    /// Distance from wheel center to each spoke tile center.
    pub ring_radius: f32,
    /// Outer diameter of the circular orbital guide ring.
    pub outer_diameter: f32,
    /// Width of each spoke tile.
    pub spoke_w: f32,
    /// Height of each spoke tile.
    pub spoke_h: f32,
    /// Diameter of the central Orbit / Pick hub.
    pub hub_diameter: f32,
    /// Total bounding square width/height of the wheel container.
    pub container_size: f32,
}

impl RadialWheelMetrics {
    /// Computes magnification-aware radial dimensions so spokes never overlap across `100%–150%`.
    #[must_use]
    pub fn current() -> Self {
        let spoke_w = crate::theme::scaled_px(72.0);
        let spoke_h = spoke_w;
        let ring_radius = crate::theme::scaled_px(130.0);
        let hub_diameter = crate::theme::scaled_px(76.0);
        let outer_diameter = ring_radius * 2.0;
        let container_size = (ring_radius * 2.0 + spoke_w + crate::theme::scaled_px(16.0)).ceil();
        Self {
            ring_radius,
            outer_diameter,
            spoke_w,
            spoke_h,
            hub_diameter,
            container_size,
        }
    }

    /// Center offset `(dx, dy)` relative to the container center for spoke `idx` (`0..8`),
    /// clockwise from 12 o'clock (`-π/2`).
    #[must_use]
    pub fn spoke_offset(&self, idx: usize) -> (f32, f32) {
        let angle = -std::f32::consts::FRAC_PI_2 + (idx as f32) * (TAU / 8.0);
        (
            self.ring_radius * angle.cos(),
            self.ring_radius * angle.sin(),
        )
    }

    /// Top-left `(x, y)` inside the wheel container for spoke `idx`.
    #[must_use]
    pub fn spoke_top_left(&self, idx: usize) -> (f32, f32) {
        let half = self.container_size * 0.5;
        let (dx, dy) = self.spoke_offset(idx);
        (
            (half + dx - self.spoke_w * 0.5).round(),
            (half + dy - self.spoke_h * 0.5).round(),
        )
    }
}

/// Clamps the desired wheel center `(cx, cy)` inside a viewport of `(vp_w, vp_h)` so every spoke
/// stays fully visible and clickable.
#[must_use]
pub fn clamp_wheel_center(
    desired: Option<(f32, f32)>,
    vp_w: f32,
    vp_h: f32,
    metrics: RadialWheelMetrics,
) -> (f32, f32) {
    let half = metrics.container_size * 0.5 + 10.0;
    let cx_default = (vp_w * 0.5).max(half);
    let cy_default = (vp_h * 0.5).max(half);
    let (raw_x, raw_y) = desired.unwrap_or((cx_default, cy_default));
    let cx = if vp_w > half * 2.0 {
        raw_x.clamp(half, vp_w - half)
    } else {
        vp_w * 0.5
    };
    let cy = if vp_h > half * 2.0 {
        raw_y.clamp(half, vp_h - half)
    } else {
        vp_h * 0.5
    };
    (cx, cy)
}

fn is_spoke_active(id: RadialToolId, mode: TransformGizmoMode) -> bool {
    matches!(
        (id, mode),
        (RadialToolId::Draw, TransformGizmoMode::Draw)
            | (RadialToolId::BoxFill, TransformGizmoMode::ShapeFill)
            | (RadialToolId::Sculpt, TransformGizmoMode::Sculpt)
            | (RadialToolId::Move, TransformGizmoMode::Translate)
            | (RadialToolId::Select, TransformGizmoMode::BoxSelect)
            | (RadialToolId::Rotate, TransformGizmoMode::Rotate)
    )
}

/// Executes a radial spoke selection and closes the wheel cleanly.
pub fn execute_radial_tool(
    id: RadialToolId,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    ui.close_radial_wheel();
    match id {
        RadialToolId::Draw => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::Draw);
            ui.bump_scene();
        }
        RadialToolId::BoxFill => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
            ui.bump_scene();
        }
        RadialToolId::Sculpt => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::Sculpt);
            ui.bump_scene();
        }
        RadialToolId::Move => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::Translate);
            ui.bump_scene();
        }
        RadialToolId::Select => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::BoxSelect);
            ui.bump_scene();
        }
        RadialToolId::Rotate => {
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::Rotate);
            ui.bump_scene();
        }
        RadialToolId::Relax => {
            let mut st = state.borrow_mut();
            if st.assembly.atoms.is_empty() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Add atoms before running geometry relaxation.");
            } else if !st.worker.is_busy() {
                st.request_relax();
                drop(st);
                ui.bump_scene();
            }
        }
        RadialToolId::ThermalMd => {
            let mut st = state.borrow_mut();
            if st.assembly.atoms.is_empty() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Add atoms before running 300 K thermal dynamics.");
            } else if !st.worker.is_busy() {
                st.request_thermal_md();
                drop(st);
                ui.bump_scene();
            }
        }
    }
}

/// Builds the reactive viewport-hosted **Radial Tool Wheel** overlay (`build_workbench_shell`).
pub fn build_viewport_radial_wheel(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "viewport-radial-wheel-host",
        clone!([state, ui], move || {
            let is_open = ui.radial_wheel_open.get();
            if !is_open {
                return View::new()
                    .key("viewport-radial-wheel-closed")
                    .with_style(|s| {
                        s.position(Position::Absolute)
                            .left(0.0)
                            .top(0.0)
                            .width(0.0)
                            .height(0.0)
                            .pointer_events(false)
                    });
            }

            let _dark = ui.dark_mode.get();
            let _ui_size = ui.ui_size.get();
            let _scene = ui.scene_rev.get();
            let _actions_rev = ui.actions.revision().get();
            let desired_pos = ui.radial_wheel_pos.get();

            let (active_mode, is_design, is_busy, vp_size) = {
                let st = state.borrow();
                (
                    st.transform_gizmo_mode,
                    st.active_mode == WorkbenchMode::Design && !st.factory_scene_mounted,
                    st.worker.is_busy(),
                    st.viewport_logical_size,
                )
            };
            if !is_design {
                return View::new()
                    .key("viewport-radial-wheel-inactive")
                    .with_style(|s| {
                        s.position(Position::Absolute)
                            .left(0.0)
                            .top(0.0)
                            .width(0.0)
                            .height(0.0)
                            .pointer_events(false)
                    });
            }

            build_radial_wheel_overlay(&state, &ui, active_mode, is_busy, desired_pos, vp_size)
        }),
    )
}

/// Pure view constructor for the open radial wheel (exposed directly for headless layout tests).
pub fn build_radial_wheel_overlay(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    active_mode: TransformGizmoMode,
    is_busy: bool,
    desired_pos: Option<(f32, f32)>,
    vp_size: [f32; 2],
) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let metrics = RadialWheelMetrics::current();
    let vp_w = vp_size[0].max(metrics.container_size + 24.0);
    let vp_h = vp_size[1].max(metrics.container_size + 24.0);
    let (cx, cy) = clamp_wheel_center(desired_pos, vp_w, vp_h, metrics);
    let left_px = (cx - metrics.container_size * 0.5).round();
    let top_px = (cy - metrics.container_size * 0.5).round();
    let ring_inset = ((metrics.container_size - metrics.outer_diameter) * 0.5).round();
    let hub_inset = ((metrics.container_size - metrics.hub_diameter) * 0.5).round();
    let icon_sz = crate::theme::scaled_px(17.0);

    let mut wheel_children: Vec<View> = Vec::with_capacity(11);

    // 1. Subtle circular orbital ring behind all spokes.
    wheel_children.push(
        View::new()
            .key("viewport-radial-ring")
            .with_style(move |s| {
                s.position(Position::Absolute)
                    .left(ring_inset)
                    .top(ring_inset)
                    .width(metrics.outer_diameter)
                    .height(metrics.outer_diameter)
                    .corner_radius(Radius::Full)
                    .background(tc.surface.with_alpha(0.76))
                    .border(1.5, tc.border)
                    .pointer_events(false)
            }),
    );

    // 2. Central Orbit / Pick hub.
    let orbit_active = active_mode == TransformGizmoMode::Off;
    let hub_bg = tc.surface_elevated;
    let hub_border = if orbit_active { tc.primary } else { tc.border };
    let hub_icon_col = if orbit_active {
        tc.primary
    } else {
        tc.text_secondary
    };
    let hub_btn = Tooltip::new("Return to Orbit / Pick mode and close radial wheel (Esc)")
        .trigger(
            interactive_surface(
                vstack([
                    icon(icons::POINTER)
                        .size(icon_sz)
                        .color(hub_icon_col)
                        .build()
                        .no_shrink(),
                    label("Orbit")
                        .caption()
                        .color(if orbit_active { tc.primary } else { tc.text })
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Px(2.0))
                .align(AlignItems::Center)
                .justify(JustifyContent::Center)
                .build()
                .with_style(move |s| {
                    let s = s.fill().corner_radius(Radius::Full);
                    if orbit_active {
                        s.background(tc.primary.with_alpha(0.16))
                    } else {
                        s
                    }
                }),
            )
            .key("radial-wheel-center")
            .role(Role::Button)
            .label("Orbit / Pick (close radial wheel)")
            .selected(orbit_active)
            .background(hub_bg)
            .corner_radius(Radius::Full)
            .border(if orbit_active { 2.0 } else { 1.0 }, hub_border)
            .on_click(clone!([state, ui], move || {
                state
                    .borrow_mut()
                    .activate_transform_gizmo_mode(TransformGizmoMode::Off);
                ui.close_radial_wheel();
                ui.bump_scene();
            }))
            .build()
            .with_style(move |s| {
                s.width(metrics.hub_diameter)
                    .height(metrics.hub_diameter)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
            }),
        )
        .build()
        .with_style(move |s| {
            s.position(Position::Absolute)
                .left(hub_inset)
                .top(hub_inset)
                .width(metrics.hub_diameter)
                .height(metrics.hub_diameter)
        });
    wheel_children.push(hub_btn);

    // 3. Eight symmetric tool spokes arranged clockwise from 12 o'clock.
    for (idx, spec) in RADIAL_SPOKES.iter().enumerate() {
        let (sx, sy) = metrics.spoke_top_left(idx);
        let active = is_spoke_active(spec.id, active_mode);
        let disabled = is_busy && matches!(spec.id, RadialToolId::Relax | RadialToolId::ThermalMd);
        let bg = tc.surface_elevated;
        let border_col = if active { tc.primary } else { tc.border };
        let fg = if disabled {
            tc.text_tertiary
        } else if active {
            tc.primary
        } else {
            tc.text
        };
        let tip = keybindings::label_with_shortcut(spec.hint, &ui.actions, spec.action);
        let id = spec.id;

        let tile = Tooltip::new(tip)
            .trigger(
                interactive_surface(
                    vstack([
                        icon(spec.icon).size(icon_sz).color(fg).build().no_shrink(),
                        label(spec.title).caption().color(fg).build().no_shrink(),
                    ])
                    .gap(Space::Px(3.0))
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .build()
                    .with_style(move |s| {
                        let s = s.fill().corner_radius(Radius::Full);
                        if active {
                            s.background(tc.primary.with_alpha(0.16))
                        } else {
                            s
                        }
                    }),
                )
                .key(format!("radial-wheel-spoke-{idx}"))
                .role(Role::Button)
                .label(format!("Radial tool: {}", spec.title))
                .selected(active)
                .disabled(disabled)
                .background(bg)
                .corner_radius(Radius::Full)
                .border(if active { 2.0 } else { 1.0 }, border_col)
                .on_click(clone!([state, ui], move || {
                    if !disabled {
                        execute_radial_tool(id, &state, &ui);
                    }
                }))
                .build()
                .with_style(move |s| {
                    s.width(metrics.spoke_w)
                        .height(metrics.spoke_h)
                        .align(AlignItems::Center)
                        .justify(JustifyContent::Center)
                }),
            )
            .build()
            .with_style(move |s| {
                s.position(Position::Absolute)
                    .left(sx)
                    .top(sy)
                    .width(metrics.spoke_w)
                    .height(metrics.spoke_h)
            });
        wheel_children.push(tile);
    }

    let wheel_box = View::new()
        .key("viewport-radial-wheel-box")
        .with_style(move |s| {
            s.position(Position::Absolute)
                .left(left_px)
                .top(top_px)
                .width(metrics.container_size)
                .height(metrics.container_size)
                .z_index(46.0)
        })
        .children(wheel_children);

    // Click-outside scrim strictly inside the viewport host (no hover background flash).
    let scrim = View::new()
        .key("viewport-radial-scrim")
        .role(Role::Button)
        .label("Dismiss radial tool wheel")
        .on_click(clone!([ui], move || {
            ui.close_radial_wheel();
        }))
        .with_style(move |s| {
            s.position(Position::Absolute)
                .left(0.0)
                .top(0.0)
                .width_percent(100.0)
                .height_percent(100.0)
                .background(tc.background.with_alpha(0.28))
                .z_index(45.0)
        });

    View::new()
        .key("viewport-radial-wheel-layer")
        .with_style(|s| {
            s.position(Position::Absolute)
                .left(0.0)
                .top(0.0)
                .width_percent(100.0)
                .height_percent(100.0)
                .z_index(45.0)
        })
        .children(vec![scrim, wheel_box])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_wheel_spokes_never_overlap_and_stay_within_bounds() {
        let metrics = RadialWheelMetrics::current();
        assert_eq!(
            metrics.spoke_w, metrics.spoke_h,
            "medallion spokes must be circular (equal width and height)"
        );
        let half = metrics.container_size * 0.5;
        let mut rects = Vec::new();
        let mut centers = Vec::new();
        for i in 0..RADIAL_SPOKES.len() {
            let (x, y) = metrics.spoke_top_left(i);
            assert!(x >= 0.0 && y >= 0.0, "spoke {i} went negative: ({x}, {y})");
            assert!(
                x + metrics.spoke_w <= metrics.container_size + 1.0
                    && y + metrics.spoke_h <= metrics.container_size + 1.0,
                "spoke {i} exceeded container {}",
                metrics.container_size
            );
            let cx = x + metrics.spoke_w * 0.5;
            let cy = y + metrics.spoke_h * 0.5;
            let radial_dist = (cx - half).hypot(cy - half);
            assert!(
                (radial_dist - metrics.ring_radius).abs() <= 1.0,
                "spoke {i} radial distance {radial_dist:.2} deviated from ring_radius {}",
                metrics.ring_radius
            );
            centers.push((cx, cy));
            rects.push((x, y, x + metrics.spoke_w, y + metrics.spoke_h));
        }
        let expected_chord = 2.0 * metrics.ring_radius * (std::f32::consts::PI / 8.0).sin();
        for i in 0..centers.len() {
            let (ax, ay) = centers[i];
            let (bx, by) = centers[(i + 1) % centers.len()];
            let chord = (ax - bx).hypot(ay - by);
            assert!(
                (chord - expected_chord).abs() <= 1.5,
                "adjacent spokes {i}..{} spacing {chord:.2} deviated from uniform {expected_chord:.2}",
                (i + 1) % centers.len()
            );
        }
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let (ax0, ay0, ax1, ay1) = rects[i];
                let (bx0, by0, bx1, by1) = rects[j];
                let overlaps = ax0 < bx1 && ax1 > bx0 && ay0 < by1 && ay1 > by0;
                assert!(
                    !overlaps,
                    "spokes {i} and {j} overlap: {:?} vs {:?}",
                    rects[i], rects[j]
                );
            }
        }
    }

    #[test]
    fn clamp_wheel_center_keeps_wheel_inside_viewport() {
        let metrics = RadialWheelMetrics::current();
        let (cx, cy) = clamp_wheel_center(Some((12.0, 8.0)), 900.0, 640.0, metrics);
        let half = metrics.container_size * 0.5;
        assert!(cx - half >= 0.0 && cy - half >= 0.0);
        let (cx2, cy2) = clamp_wheel_center(Some((895.0, 635.0)), 900.0, 640.0, metrics);
        assert!(cx2 + half <= 900.0 && cy2 + half <= 640.0);
    }
}

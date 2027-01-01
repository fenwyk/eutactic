//! MSEP.one-style Freehand Atom/Bond Drawing, Interactive 3D Box/Shape Crystal Fill,
//! 2D Marquee Selection + Cluster Clipboard, and Simple (Beginner) Mode Inspector/HUD.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    NewMachineTemplate, RecipeMotif, RecipePassivantKind, ShapeFillKind, ShapeFillMode,
    ShapeFillSpec,
};
use eutactic_core::{Assembly, BondOrder, Element, GhostValenceSite, NanomechMotif};
use glam::Vec3;
use lumina::{AlignItems, Position, Radius, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, NumberInputState, badge, button, number_input,
    segmented_control_controlled, select_with_state, toggle, with_control_size,
};

use crate::icons;
use crate::preferences::WorkspaceProfile;
use crate::renderer::{
    FreehandAtomAnchor, FreehandGhostOverlay, ShapeFillHandle, ShapeFillOverlay, TransformGizmoMode,
};
use crate::state::{WorkbenchState, WorkbenchUi, format_count};

/// Curated fast-access elements for the Freehand Draw palette.
pub const DRAW_ELEMENT_PALETTE: &[(Element, &str)] = &[
    (Element::C, "C"),
    (Element::H, "H"),
    (Element::N, "N"),
    (Element::O, "O"),
    (Element::Si, "Si"),
    (Element::S, "S"),
    (Element::F, "F"),
    (Element::Cl, "Cl"),
];

const SHAPE_MOTIF_LABELS: &[&str] = &[
    "Cubic Diamond",
    "Silicon",
    "3C Silicon Carbide",
    "Lonsdaleite",
];

const SHAPE_PASSIVANT_LABELS: &[&str] = &[
    "Hydrogen (H)",
    "Fluorine (F)",
    "Chlorine (Cl)",
    "Bare active site",
];

/// Curated beginner-friendly building-block stamps exposed in Simple Mode to bridge single-atom
/// drawing and bulk 3D crystal box fills in one click.
pub const SIMPLE_FRAGMENT_STAMPS: &[(NanomechMotif, &str)] = &[
    (NanomechMotif::AdamantaneCage, "Adamantane"),
    (NanomechMotif::DiamantaneCage, "Diamantane"),
    (NanomechMotif::OrthoBenzyneCarrier, "Aromatic Ring"),
    (NanomechMotif::AlkyneRigidLinker, "Alkyne Linker"),
    (NanomechMotif::CntStub55, "(5,5) CNT Stub"),
    (NanomechMotif::FluorosilaneAnchor, "Fluoro Cap"),
];

fn simple_stamp_short_name(motif: NanomechMotif) -> &'static str {
    SIMPLE_FRAGMENT_STAMPS
        .iter()
        .find_map(|&(m, lbl)| (m == motif).then_some(lbl))
        .unwrap_or(motif.display_name())
}

/// Mutable authoring state owned by [`WorkbenchState`] for Freehand Draw (`A`),
/// 3D Box/Shape Fill (`B`), 2D Marquee Selection (`Q`), and Cluster Clipboard (`⌘C`/`⌘V`).
#[derive(Debug, Clone)]
pub struct FreehandAuthorState {
    /// Element placed by the Freehand Draw (`A`) tool.
    pub draw_element: Element,
    /// Bond order created when extending or connecting atoms in Freehand Draw (`A`).
    pub draw_bond_order: BondOrder,
    /// Automatically cap newly placed/grown heavy atoms with terminal hydrogens.
    pub auto_passivate_h: bool,
    /// Run fast `< 5 ms` local FIRE settling around newly placed atoms automatically.
    pub auto_relax: bool,
    /// When `true`, clicking an atom in `Draw (A)` erases it (or dragging atom-to-atom cuts a bond).
    pub draw_erase_mode: bool,
    /// Optional armed quick fragment stamp applied on click in `Draw (A)` mode.
    pub draw_fragment_stamp: Option<NanomechMotif>,
    /// Atom index currently hovered in Freehand Draw (`A`) mode.
    pub hovered_atom: Option<usize>,
    /// Primary ghost valence placement site under the cursor in Freehand Draw (`A`).
    pub hovered_ghost_site: Option<GhostValenceSite>,
    /// World-space ghost drop position on the working plane when hovering empty space in Draw (`A`).
    pub plane_ghost_pos: Option<Vec3>,
    /// Source atom index when click-dragging from Atom A to Atom B in Draw (`A`) to form/cycle a bond.
    pub draw_drag_from_atom: Option<usize>,
    /// Current cursor world point while dragging a new covalent bond in Draw (`A`).
    pub draw_drag_cursor_world: Option<Vec3>,
    /// Active 3D Box / Cylinder / Sphere crystal fill or carve specification.
    pub shape_spec: ShapeFillSpec,
    /// Currently hovered or actively dragged 3D handle on the Shape Fill wireframe.
    pub shape_active_handle: Option<ShapeFillHandle>,
    /// `true` while dragging a face or center handle of the 3D Shape Fill wireframe.
    pub shape_dragging: bool,
    /// Previous normalized viewport UV during an active Shape Fill handle drag.
    pub shape_drag_last_uv: [f32; 2],
    /// `true` while sketching a brand-new box footprint directly in the 3D viewport.
    pub shape_sketching: bool,
    /// World-space anchor point where the user started sketching a 3D box footprint.
    pub shape_sketch_anchor: Vec3,
    /// `true` while dragging a 2D screen-space marquee rectangle in `BoxSelect` (`Q`) mode.
    pub marquee_dragging: bool,
    /// Start pixel coordinate `(local_x, local_y)` of the 2D marquee rectangle.
    pub marquee_start_px: [f32; 2],
    /// Current pixel coordinate `(local_x, local_y)` of the 2D marquee rectangle.
    pub marquee_cur_px: [f32; 2],
    /// Start normalized UV `(u, v)` of the 2D marquee rectangle.
    pub marquee_start_uv: [f32; 2],
    /// Current normalized UV `(u, v)` of the 2D marquee rectangle.
    pub marquee_cur_uv: [f32; 2],
    /// Whether `Shift` was held at marquee pointer-down (extends existing selection).
    pub marquee_additive: bool,
    /// Self-contained copied atom cluster (survives deletion of source atoms).
    pub clipboard_cluster: Option<Assembly>,
    /// Monotonic paste counter used to stagger consecutive pastes cleanly.
    pub clipboard_paste_count: usize,
    /// `true` when direct freehand atom/bond edits exist on top of an active recipe.
    pub has_freehand_edits: bool,
}

impl Default for FreehandAuthorState {
    fn default() -> Self {
        Self {
            draw_element: Element::C,
            draw_bond_order: BondOrder::Single,
            auto_passivate_h: true,
            auto_relax: true,
            draw_erase_mode: false,
            draw_fragment_stamp: None,
            hovered_atom: None,
            hovered_ghost_site: None,
            plane_ghost_pos: None,
            draw_drag_from_atom: None,
            draw_drag_cursor_world: None,
            shape_spec: ShapeFillSpec::default(),
            shape_active_handle: None,
            shape_dragging: false,
            shape_drag_last_uv: [0.0, 0.0],
            shape_sketching: false,
            shape_sketch_anchor: Vec3::ZERO,
            marquee_dragging: false,
            marquee_start_px: [0.0, 0.0],
            marquee_cur_px: [0.0, 0.0],
            marquee_start_uv: [0.0, 0.0],
            marquee_cur_uv: [0.0, 0.0],
            marquee_additive: false,
            clipboard_cluster: None,
            clipboard_paste_count: 0,
            has_freehand_edits: false,
        }
    }
}

impl FreehandAuthorState {
    /// Clears transient hover and drag states when leaving an authoring tool.
    pub fn clear_transient(&mut self) {
        self.hovered_atom = None;
        self.hovered_ghost_site = None;
        self.plane_ghost_pos = None;
        self.draw_drag_from_atom = None;
        self.draw_drag_cursor_world = None;
        self.shape_active_handle = None;
        self.shape_dragging = false;
        self.shape_sketching = false;
        self.marquee_dragging = false;
    }

    /// Builds the 3D ghost atom/bond overlay for `TransformGizmoMode::Draw`.
    #[must_use]
    pub fn build_ghost_overlay(
        &self,
        assembly: &Assembly,
        camera_eye: Vec3,
    ) -> Option<FreehandGhostOverlay> {
        let mut overlay = FreehandGhostOverlay::default();
        let posed = assembly.posed_positions();
        if self.draw_erase_mode {
            if let Some(hov_idx) = self.hovered_atom
                && let (Some(&p), Some(atom)) = (posed.get(hov_idx), assembly.atoms.get(hov_idx))
            {
                let center = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
                let mut outward = Vec3::ZERO;
                for bond in &atom.bonds {
                    if let Some(&nb_p) = posed.get(bond.target()) {
                        let nb = Vec3::new(nb_p.x as f32, nb_p.y as f32, nb_p.z as f32);
                        outward += (center - nb).normalize_or_zero();
                    }
                }
                let outward_dir = if outward.length_squared() > 1.0e-4 {
                    outward.normalize()
                } else {
                    (camera_eye - center).normalize_or(Vec3::Z)
                };
                overlay.erase_target = Some(FreehandAtomAnchor {
                    center,
                    element: atom.element,
                    outward_dir,
                });
                return Some(overlay);
            }
            return None;
        }
        if let Some(src_idx) = self.draw_drag_from_atom
            && let Some(&p0) = posed.get(src_idx)
        {
            let start = Vec3::new(p0.x as f32, p0.y as f32, p0.z as f32);
            if let Some(dst_idx) = self.hovered_atom
                && dst_idx != src_idx
                && let Some(&p1) = posed.get(dst_idx)
            {
                let end = Vec3::new(p1.x as f32, p1.y as f32, p1.z as f32);
                overlay.ghost_bonds.push((start, end, true));
                return Some(overlay);
            }
            if let Some(cur) = self.draw_drag_cursor_world {
                overlay.ghost_bonds.push((start, cur, true));
                overlay.ghost_atoms.push((cur, self.draw_element, true));
                return Some(overlay);
            }
        }

        if let Some(site) = self.hovered_ghost_site {
            let p_ghost = Vec3::new(site.pos.x as f32, site.pos.y as f32, site.pos.z as f32);
            overlay.ghost_atoms.push((p_ghost, self.draw_element, true));
            let mut outward_dir = Vec3::Z;
            if let Some(&host_p) = posed.get(site.host_idx) {
                let p_host = Vec3::new(host_p.x as f32, host_p.y as f32, host_p.z as f32);
                overlay.ghost_bonds.push((p_host, p_ghost, true));
                outward_dir = (p_ghost - p_host).normalize_or(Vec3::Z);
            }
            let anchor_idx = site.replace_terminal.unwrap_or(site.host_idx);
            if let (Some(&ap), Some(anchor_atom)) =
                (posed.get(anchor_idx), assembly.atoms.get(anchor_idx))
            {
                overlay.hovered_anchor = Some(FreehandAtomAnchor {
                    center: Vec3::new(ap.x as f32, ap.y as f32, ap.z as f32),
                    element: anchor_atom.element,
                    outward_dir,
                });
            }
            return Some(overlay);
        }

        if let Some(p_plane) = self.plane_ghost_pos {
            overlay.ghost_atoms.push((p_plane, self.draw_element, true));
            return Some(overlay);
        }
        None
    }

    /// Builds the 3D wireframe overlay for `TransformGizmoMode::ShapeFill`.
    #[must_use]
    pub fn build_shape_overlay(&self) -> ShapeFillOverlay {
        ShapeFillOverlay {
            kind: self.shape_spec.kind,
            mode: self.shape_spec.mode,
            center: Vec3::new(
                self.shape_spec.center_a[0] as f32,
                self.shape_spec.center_a[1] as f32,
                self.shape_spec.center_a[2] as f32,
            ),
            half_extents: Vec3::new(
                self.shape_spec.half_extents_a[0] as f32,
                self.shape_spec.half_extents_a[1] as f32,
                self.shape_spec.half_extents_a[2] as f32,
            ),
            wall_thickness_a: self.shape_spec.wall_thickness_a as f32,
            active_handle: self.shape_active_handle,
        }
    }

    /// Returns `(left, top, width, height)` in viewport-local pixels when a 2D drag marquee is active.
    #[must_use]
    pub fn marquee_rect_px(&self) -> Option<(f32, f32, f32, f32)> {
        if !self.marquee_dragging {
            return None;
        }
        let x0 = self.marquee_start_px[0].min(self.marquee_cur_px[0]);
        let y0 = self.marquee_start_px[1].min(self.marquee_cur_px[1]);
        let w = (self.marquee_cur_px[0] - self.marquee_start_px[0]).abs();
        let h = (self.marquee_cur_px[1] - self.marquee_start_px[1]).abs();
        (w >= 3.0 || h >= 3.0).then_some((x0, y0, w.max(2.0), h.max(2.0)))
    }
}

/// Converts a `ShapeFill` motif dropdown index into a [`RecipeMotif`].
#[must_use]
pub fn shape_motif_from_index(idx: usize) -> RecipeMotif {
    match idx {
        1 => RecipeMotif::Silicon { a: None },
        2 => RecipeMotif::Sic3c { a: None },
        3 => RecipeMotif::Lonsdaleite,
        _ => RecipeMotif::CubicDiamond { a: None },
    }
}

/// Converts a [`RecipeMotif`] into its dropdown index.
#[must_use]
pub const fn shape_motif_to_index(motif: &RecipeMotif) -> usize {
    match motif {
        RecipeMotif::Silicon { .. } => 1,
        RecipeMotif::Sic3c { .. } => 2,
        RecipeMotif::Lonsdaleite => 3,
        RecipeMotif::CubicDiamond { .. } | RecipeMotif::Custom { .. } => 0,
    }
}

/// Converts a `ShapeFill` passivant dropdown index into a [`RecipePassivantKind`].
#[must_use]
pub const fn shape_passivant_from_index(idx: usize) -> RecipePassivantKind {
    match idx {
        1 => RecipePassivantKind::Fluorine,
        2 => RecipePassivantKind::Chlorine,
        3 => RecipePassivantKind::Bare,
        _ => RecipePassivantKind::Hydrogen,
    }
}

/// Converts a [`RecipePassivantKind`] into its dropdown index.
#[must_use]
pub const fn shape_passivant_to_index(pass: RecipePassivantKind) -> usize {
    match pass {
        RecipePassivantKind::Hydrogen => 0,
        RecipePassivantKind::Fluorine => 1,
        RecipePassivantKind::Chlorine => 2,
        RecipePassivantKind::Bare => 3,
    }
}

/// Translucent Lattice Optical-Teal 2D selection marquee rectangle rendered inside `center_host`.
pub fn build_viewport_marquee_overlay(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-marquee-overlay",
        clone!([state, ui], move || {
            let _hud = ui.hud_rev.get();
            let rect = state.borrow().authoring.marquee_rect_px();
            let Some((left, top, width, height)) = rect else {
                return View::new().key("viewport-marquee-hidden");
            };
            let tc = ThemeContext::current_theme().colors().clone();
            View::new()
                .key("viewport-marquee-box")
                .with_style(move |s| {
                    s.position(Position::Absolute)
                        .left(left)
                        .top(top)
                        .width(width)
                        .height(height)
                        .background(tc.primary.with_alpha(0.14))
                        .border(1.5, tc.primary)
                        .corner_radius(Radius::Px(2.0))
                })
        }),
    )
}

/// Calm bottom-center onboarding strip shown only on an empty 0-atom canvas so the center of the
/// 3D viewport stays 100% open and clickable for dropping the first atom.
pub fn build_viewport_empty_canvas_hint(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-empty-canvas-hint-host",
        clone!([state, ui], move || {
            let _scene = ui.scene_rev.get();
            let _hud = ui.hud_rev.get();
            let _dark = ui.dark_mode.get();
            let tc = ThemeContext::current_theme().colors().clone();
            let (show, draw_elem) = {
                let st = state.borrow();
                let vis = st.assembly.atoms.is_empty()
                    && st.active_mode == crate::state::WorkbenchMode::Design
                    && !st.factory_scene_mounted
                    && st.transform_gizmo_mode != TransformGizmoMode::ShapeFill;
                (vis, st.authoring.draw_element)
            };
            if !show {
                return View::new().key("viewport-empty-canvas-hint-hidden");
            }

            let card = with_control_size(ControlSize::Small, || {
                hstack([
                    label(format!(
                        "Empty Canvas — click anywhere to place {}, or start with:",
                        draw_elem.display_name()
                    ))
                    .caption()
                    .secondary()
                    .build()
                    .no_shrink(),
                    button(format!("Drop {} at Origin", draw_elem.symbol()))
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::PENCIL_DRAW)
                        .on_click(clone!([state, ui], move || {
                            let desc = state.borrow_mut().drop_starter_atom_at_origin();
                            let _ = ui.toasts.info(desc);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("empty-canvas-drop-origin-btn")
                        .no_shrink(),
                    button("CH₄ Seed")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PLUS)
                        .on_click(clone!([state, ui], move || {
                            ui.start_freehand_seed_canvas(&state);
                        }))
                        .build()
                        .key("empty-canvas-ch4-btn")
                        .no_shrink(),
                    button(crate::keybindings::label_with_shortcut(
                        "3D Box",
                        &ui.actions,
                        crate::keybindings::TOOL_SHAPE_FILL,
                    ))
                    .variant(ButtonVariant::Primary)
                    .icon(icons::BOX_SHAPE)
                    .on_click(clone!([state, ui], move || {
                        state
                            .borrow_mut()
                            .activate_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("empty-canvas-box-btn")
                    .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .padding(Space::Sm)
                .build()
            })
            .key("viewport-empty-canvas-hint")
            .with_style(move |s| {
                s.background(tc.surface.with_alpha(0.92))
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
            });

            View::new()
                .key("viewport-empty-canvas-hint-row")
                .with_style(|s| s.position(Position::Absolute).bottom(16.0).left(12.0))
                .child(card)
        }),
    )
}

/// Contextual floating authoring sub-bar anchored just below the top-left gizmo strip whenever
/// `Draw (A)`, `Box Fill (B)`, or `Select (Q)` is active.
pub fn build_viewport_authoring_subbar(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> View {
    component(
        "viewport-authoring-subbar",
        clone!([state, ui], move || {
            let _hud = ui.hud_rev.get();
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let is_simple = ui.workspace_profile.get().is_simple();
            let tc = ThemeContext::current_theme().colors().clone();
            let inset = ThemeContext::current_theme().spacing().sm;

            let (
                mode,
                visible,
                draw_elem,
                draw_order,
                auto_h,
                auto_relax,
                draw_erase,
                draw_stamp,
                shape_spec,
                active_handle,
                sel_count,
                has_clipboard,
                is_busy,
                unit,
            ) = {
                let st = state.borrow();
                let vis = st.active_mode == crate::state::WorkbenchMode::Design
                    && !st.factory_scene_mounted
                    && matches!(
                        st.transform_gizmo_mode,
                        TransformGizmoMode::Draw
                            | TransformGizmoMode::ShapeFill
                            | TransformGizmoMode::BoxSelect
                    );
                (
                    st.transform_gizmo_mode,
                    vis,
                    st.authoring.draw_element,
                    st.authoring.draw_bond_order,
                    st.authoring.auto_passivate_h,
                    st.authoring.auto_relax,
                    st.authoring.draw_erase_mode,
                    st.authoring.draw_fragment_stamp,
                    st.authoring.shape_spec.clone(),
                    st.authoring.shape_active_handle,
                    st.active_edit_atoms().len(),
                    st.authoring.clipboard_cluster.is_some(),
                    st.worker.is_busy(),
                    st.length_unit,
                )
            };

            if !visible {
                return View::new().key("viewport-authoring-subbar-hidden");
            }

            // In Simple Mode, all Draw / Box / Select controls live in the expanded Simple Builder
            // sidebar — only show a compact status pill here when Erase or a Stamp is armed so
            // there is zero duplicated chrome or competing Primary button.
            if is_simple {
                if mode == TransformGizmoMode::Draw && (draw_erase || draw_stamp.is_some()) {
                    let pill = with_control_size(ControlSize::Small, || {
                        if draw_erase {
                            hstack([
                                badge("Erasing · Click atom or drag bond to cut")
                                    .variant(BadgeVariant::Warning)
                                    .build()
                                    .no_shrink(),
                                button("Done")
                                    .variant(ButtonVariant::Ghost)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        st.authoring.draw_erase_mode = false;
                                        st.gpu_dirty = true;
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("simple-subbar-done-erase-btn")
                                    .no_shrink(),
                            ])
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .padding(Space::Px(3.0))
                            .build()
                        } else {
                            let stamp_name = draw_stamp
                                .map(simple_stamp_short_name)
                                .unwrap_or("Fragment");
                            hstack([
                                badge(format!("Stamp {stamp_name} · Click any H atom"))
                                    .variant(BadgeVariant::Success)
                                    .build()
                                    .no_shrink(),
                                button("Cancel")
                                    .variant(ButtonVariant::Ghost)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        st.authoring.draw_fragment_stamp = None;
                                        st.gpu_dirty = true;
                                        drop(st);
                                        ui.bump_scene();
                                    }))
                                    .build()
                                    .key("simple-subbar-cancel-stamp-btn")
                                    .no_shrink(),
                            ])
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .padding(Space::Px(3.0))
                            .build()
                        }
                    });
                    return View::new()
                        .key("viewport-authoring-subbar-host")
                        .with_style(move |s| {
                            s.position(Position::Absolute)
                                .top(inset + 38.0)
                                .left(inset)
                                .background(tc.surface.with_alpha(0.92))
                                .corner_radius(Radius::Sm)
                                .border(1.0, tc.border)
                        })
                        .child(pill);
                }
                return View::new().key("viewport-authoring-subbar-hidden");
            }

            let card = with_control_size(ControlSize::Small, || match mode {
                TransformGizmoMode::Draw => {
                    let mut row1: Vec<View> = Vec::new();
                    for &(el, sym) in DRAW_ELEMENT_PALETTE {
                        let active = !draw_erase && draw_stamp.is_none() && draw_elem == el;
                        row1.push(
                            Tooltip::new(format!("Place {} atoms", el.display_name()))
                                .trigger(
                                    button(sym)
                                        .variant(if active {
                                            ButtonVariant::Primary
                                        } else {
                                            ButtonVariant::Ghost
                                        })
                                        .active(active)
                                        .on_click(clone!([state, ui], move || {
                                            {
                                                let mut st = state.borrow_mut();
                                                st.authoring.draw_element = el;
                                                st.authoring.draw_erase_mode = false;
                                                st.authoring.draw_fragment_stamp = None;
                                                st.gpu_dirty = true;
                                            }
                                            ui.bump_hud();
                                        }))
                                        .build()
                                        .key(format!("draw-elem-{sym}"))
                                        .no_shrink(),
                                )
                                .build(),
                        );
                    }
                    let bond_sel = if draw_erase {
                        None
                    } else {
                        Some(match draw_order {
                            BondOrder::Single | BondOrder::Reconstructed => 0,
                            BondOrder::Double => 1,
                            BondOrder::Triple => 2,
                            BondOrder::Aromatic => 1,
                        })
                    };
                    let bond_seg = Tooltip::new("Covalent bond order (Single / Double / Triple)")
                        .trigger(
                            segmented_control_controlled(
                                &["1", "2", "3"],
                                bond_sel,
                                clone!([state, ui], move |idx| {
                                    let ord = match idx {
                                        1 => BondOrder::Double,
                                        2 => BondOrder::Triple,
                                        _ => BondOrder::Single,
                                    };
                                    {
                                        let mut st = state.borrow_mut();
                                        st.authoring.draw_bond_order = ord;
                                        st.authoring.draw_erase_mode = false;
                                    }
                                    ui.bump_hud();
                                }),
                            )
                            .key("draw-bond-segmented")
                            .label("Bond order")
                            .build()
                            .no_shrink(),
                        )
                        .build();
                    row1.push(bond_seg);

                    let mut row2: Vec<View> = Vec::new();
                    row2.push(
                        Tooltip::new(
                            "Erase hovered atom on click, or drag atom-to-atom to cut a bond (or hold Alt/Option+Click)",
                        )
                        .trigger(
                            button("Erase")
                                .variant(if draw_erase {
                                    ButtonVariant::Danger
                                } else {
                                    ButtonVariant::Ghost
                                })
                                .icon(icons::TRASH)
                                .active(draw_erase)
                                .on_click(clone!([state, ui], move || {
                                    {
                                        let mut st = state.borrow_mut();
                                        st.authoring.draw_erase_mode =
                                            !st.authoring.draw_erase_mode;
                                        if st.authoring.draw_erase_mode {
                                            st.authoring.draw_fragment_stamp = None;
                                        }
                                        st.gpu_dirty = true;
                                    }
                                    ui.bump_hud();
                                }))
                                .build()
                                .key("draw-erase-btn")
                                .no_shrink(),
                        )
                        .build(),
                    );
                    row2.push(
                        Tooltip::new("Automatically cap open valences with terminal hydrogens")
                            .trigger(
                                button("Auto H")
                                    .variant(if auto_h {
                                        ButtonVariant::Secondary
                                    } else {
                                        ButtonVariant::Ghost
                                    })
                                    .active(auto_h)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        st.authoring.auto_passivate_h =
                                            !st.authoring.auto_passivate_h;
                                        drop(st);
                                        ui.bump_hud();
                                    }))
                                    .build()
                                    .key("draw-auto-h-btn")
                                    .no_shrink(),
                            )
                            .build(),
                    );
                    row2.push(
                        Tooltip::new("Run fast local FIRE settling after each placed atom")
                            .trigger(
                                button("Auto Relax")
                                    .variant(if auto_relax {
                                        ButtonVariant::Secondary
                                    } else {
                                        ButtonVariant::Ghost
                                    })
                                    .active(auto_relax)
                                    .on_click(clone!([state, ui], move || {
                                        let mut st = state.borrow_mut();
                                        st.authoring.auto_relax = !st.authoring.auto_relax;
                                        drop(st);
                                        ui.bump_hud();
                                    }))
                                    .build()
                                    .key("draw-auto-relax-btn")
                                    .no_shrink(),
                            )
                            .build(),
                    );
                    if draw_erase {
                        row2.push(
                            badge("Click atom to erase · Drag to cut bond")
                                .variant(BadgeVariant::Warning)
                                .build()
                                .no_shrink(),
                        );
                    } else if let Some(stamp) = draw_stamp {
                        row2.push(
                            badge(format!(
                                "Stamp {} · Click H",
                                simple_stamp_short_name(stamp)
                            ))
                            .variant(BadgeVariant::Success)
                            .build()
                            .no_shrink(),
                        );
                    } else {
                        row2.push(
                            badge("Click atom/H to grow")
                                .variant(BadgeVariant::Info)
                                .build()
                                .no_shrink(),
                        );
                    }
                    vstack([
                        hstack(row1)
                            .gap(Space::Px(3.0))
                            .align(AlignItems::Center)
                            .build(),
                        hstack(row2)
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .build(),
                    ])
                    .gap(Space::Px(3.0))
                    .padding(Space::Px(4.0))
                    .build()
                }
                TransformGizmoMode::ShapeFill => {
                    let est = shape_spec.estimate_atoms();
                    let dims = format!(
                        "{} × {} × {}",
                        unit.format_angstrom(shape_spec.half_extents_a[0] * 2.0),
                        unit.format_angstrom(shape_spec.half_extents_a[1] * 2.0),
                        unit.format_angstrom(shape_spec.half_extents_a[2] * 2.0),
                    );
                    let kind_idx = match shape_spec.kind {
                        ShapeFillKind::Box => 0,
                        ShapeFillKind::Cylinder => 1,
                        ShapeFillKind::Sphere => 2,
                    };
                    let mode_idx = match shape_spec.mode {
                        ShapeFillMode::SolidCrystal => 0,
                        ShapeFillMode::HollowShell => 1,
                        ShapeFillMode::CarveFromSelected => 2,
                    };
                    let kind_seg = segmented_control_controlled(
                        ShapeFillKind::LABELS,
                        Some(kind_idx),
                        clone!([state, ui], move |idx| {
                            let k = ShapeFillKind::from_index(idx);
                            {
                                let mut st = state.borrow_mut();
                                st.authoring.shape_spec.kind = k;
                                st.frame_shape_fill_in_view();
                            }
                            ui.bump_scene();
                        }),
                    )
                    .key("shape-kind-segmented")
                    .label("3D shape geometry")
                    .build()
                    .no_shrink();

                    let mode_seg = segmented_control_controlled(
                        &["Solid", "Shell", "Carve"],
                        Some(mode_idx),
                        clone!([state, ui], move |idx| {
                            let m = ShapeFillMode::from_index(idx);
                            {
                                let mut st = state.borrow_mut();
                                st.authoring.shape_spec.mode = m;
                                if m == ShapeFillMode::HollowShell {
                                    let min_h = st.authoring.shape_spec.wall_thickness_a + 2.0;
                                    for h in &mut st.authoring.shape_spec.half_extents_a {
                                        if *h < min_h {
                                            *h = min_h;
                                        }
                                    }
                                }
                                st.frame_shape_fill_in_view();
                            }
                            ui.bump_scene();
                        }),
                    )
                    .key("shape-mode-segmented")
                    .label("3D shape fill mode")
                    .build()
                    .no_shrink();

                    let mut row2: Vec<View> = vec![
                        label(dims)
                            .caption()
                            .monospace()
                            .tabular_nums()
                            .secondary()
                            .build()
                            .no_shrink(),
                        badge(format!("~{} atoms", format_count(est)))
                            .variant(if est > 25_000 {
                                BadgeVariant::Warning
                            } else {
                                BadgeVariant::Info
                            })
                            .build()
                            .key("shape-fill-est-badge")
                            .no_shrink(),
                    ];
                    if let Some(h) = active_handle {
                        row2.push(
                            badge(h.label())
                                .variant(BadgeVariant::Warning)
                                .build()
                                .no_shrink(),
                        );
                    }
                    row2.push(
                        Tooltip::new(
                            "Frame the entire 3D shape wireframe and existing atoms in view",
                        )
                        .trigger(
                            button("Fit")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::FIT_VIEW)
                                .on_click(clone!([state, ui], move || {
                                    state.borrow_mut().frame_shape_fill_in_view();
                                    ui.bump_hud();
                                }))
                                .build()
                                .key("shape-fill-fit-btn")
                                .no_shrink(),
                        )
                        .build(),
                    );
                    let commit_lbl = if shape_spec.mode == ShapeFillMode::CarveFromSelected {
                        "Carve Cut"
                    } else {
                        "Fill Shape"
                    };
                    row2.push(
                        Tooltip::new(
                            "Materialize passivated crystal atoms inside the 3D wireframe (Enter)",
                        )
                        .trigger(
                            button(commit_lbl)
                                .variant(ButtonVariant::Primary)
                                .icon(icons::BOX_SHAPE)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.commit_active_shape_fill(&state);
                                }))
                                .build()
                                .key("shape-fill-commit-btn")
                                .no_shrink(),
                        )
                        .build(),
                    );

                    vstack([
                        hstack([kind_seg, mode_seg])
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .build(),
                        hstack(row2)
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .build(),
                    ])
                    .gap(Space::Px(3.0))
                    .padding(Space::Px(4.0))
                    .build()
                }
                TransformGizmoMode::BoxSelect => {
                    let mut items: Vec<View> = vec![
                        badge(if sel_count == 0 {
                            "Drag box to select · Double-click molecule".to_string()
                        } else {
                            format!("{sel_count} atom(s) selected")
                        })
                        .variant(if sel_count > 0 {
                            BadgeVariant::Success
                        } else {
                            BadgeVariant::Info
                        })
                        .build()
                        .key("marquee-sel-badge")
                        .no_shrink(),
                    ];
                    if sel_count > 0 {
                        items.push(
                            button("Copy")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::COPY)
                                .on_click(clone!([state, ui], move || {
                                    ui.copy_selected_cluster(&state);
                                }))
                                .build()
                                .key("marquee-copy-btn")
                                .no_shrink(),
                        );
                        items.push(
                            button("Duplicate")
                                .variant(ButtonVariant::Ghost)
                                .on_click(clone!([state, ui], move || {
                                    ui.duplicate_selected_cluster(&state);
                                }))
                                .build()
                                .key("marquee-dup-btn")
                                .no_shrink(),
                        );
                        items.push(
                            button("Split Part")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::SPLIT_PART)
                                .on_click(clone!([state, ui], move || {
                                    ui.split_selected_cluster_to_part(&state);
                                }))
                                .build()
                                .key("marquee-split-btn")
                                .no_shrink(),
                        );
                        items.push(
                            button("Delete")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::TRASH)
                                .on_click(clone!([state, ui], move || {
                                    ui.delete_selected_atoms(&state);
                                }))
                                .build()
                                .key("marquee-del-btn")
                                .no_shrink(),
                        );
                    }
                    if has_clipboard {
                        items.push(
                            button("Paste")
                                .variant(ButtonVariant::Secondary)
                                .on_click(clone!([state, ui], move || {
                                    ui.paste_clipboard_cluster(&state);
                                }))
                                .build()
                                .key("marquee-paste-btn")
                                .no_shrink(),
                        );
                    }
                    hstack(items)
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .padding(Space::Px(3.0))
                        .build()
                }
                _ => View::new(),
            });

            View::new()
                .key("viewport-authoring-subbar-host")
                .with_style(move |s| {
                    s.position(Position::Absolute)
                        .top(inset + 38.0)
                        .left(inset)
                        .background(tc.surface.with_alpha(0.92))
                        .corner_radius(Radius::Sm)
                        .border(1.0, tc.border)
                })
                .child(card)
        }),
    )
}

/// Contextual **3D Shape Fill** Inspector card shared by both Simple Mode and Pro Mode so power
/// users can configure crystal material, passivant, hollow shell wall thickness, and exact
/// Size/Center coordinates whenever `Box Fill (B)` is active.
pub fn build_shape_fill_inspector_card(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let (shape_spec, unit, is_busy) = {
        let st = state.borrow();
        (
            st.authoring.shape_spec.clone(),
            st.length_unit,
            st.worker.is_busy(),
        )
    };
    ui.sync_shape_fill_inputs(&shape_spec, unit);

    let unit_lbl = unit.suffix();
    let step = match unit {
        crate::state::LengthUnit::Nanometers => 0.05_f32,
        crate::state::LengthUnit::Angstroms => 0.5_f32,
    };
    let size_min = match unit {
        crate::state::LengthUnit::Nanometers => 0.3_f32,
        crate::state::LengthUnit::Angstroms => 3.0_f32,
    };
    let size_max = match unit {
        crate::state::LengthUnit::Nanometers => 12.0_f32,
        crate::state::LengthUnit::Angstroms => 120.0_f32,
    };
    let center_lim = match unit {
        crate::state::LengthUnit::Nanometers => 20.0_f32,
        crate::state::LengthUnit::Angstroms => 200.0_f32,
    };

    let mut sections: Vec<View> = Vec::new();
    sections.push(
        hstack([
            label("3D BOX & SHAPE FILL")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            Tooltip::new("Frame the 3D shape wireframe in the viewport")
                .trigger(
                    button("Fit Box")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FIT_VIEW)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().frame_shape_fill_in_view();
                            ui.bump_hud();
                        }))
                        .build()
                        .key("simple-shape-fit-btn")
                        .no_shrink(),
                )
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    let kind_idx = match shape_spec.kind {
        ShapeFillKind::Box => 0,
        ShapeFillKind::Cylinder => 1,
        ShapeFillKind::Sphere => 2,
    };
    let shape_kind_row = segmented_control_controlled(
        ShapeFillKind::LABELS,
        Some(kind_idx),
        clone!([state, ui], move |idx| {
            let k = ShapeFillKind::from_index(idx);
            {
                let mut st = state.borrow_mut();
                st.authoring.shape_spec.kind = k;
                st.frame_shape_fill_in_view();
            }
            ui.bump_scene();
        }),
    )
    .full_width(true)
    .key("simple-shape-kind-segmented")
    .label("Shape geometry")
    .build()
    .fill_width();
    sections.push(shape_kind_row);

    let mode_idx = match shape_spec.mode {
        ShapeFillMode::SolidCrystal => 0,
        ShapeFillMode::HollowShell => 1,
        ShapeFillMode::CarveFromSelected => 2,
    };
    let shape_mode_row = segmented_control_controlled(
        &["Solid Fill", "Hollow Shell", "Carve Cut"],
        Some(mode_idx),
        clone!([state, ui], move |idx| {
            let m = ShapeFillMode::from_index(idx);
            {
                let mut st = state.borrow_mut();
                st.authoring.shape_spec.mode = m;
                if m == ShapeFillMode::HollowShell {
                    let min_h = st.authoring.shape_spec.wall_thickness_a + 2.0;
                    for h in &mut st.authoring.shape_spec.half_extents_a {
                        if *h < min_h {
                            *h = min_h;
                        }
                    }
                }
                st.frame_shape_fill_in_view();
            }
            ui.bump_scene();
        }),
    )
    .full_width(true)
    .key("simple-shape-mode-segmented")
    .label("Shape fill mode")
    .build()
    .fill_width();
    sections.push(shape_mode_row);

    sections.push(
        hstack([
            select_with_state(SHAPE_MOTIF_LABELS, &ui.shape_motif_select)
                .label("Shape crystal motif")
                .on_change(clone!([state, ui], move |idx, _| {
                    state.borrow_mut().authoring.shape_spec.motif = shape_motif_from_index(idx);
                    ui.bump_hud();
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            select_with_state(SHAPE_PASSIVANT_LABELS, &ui.shape_passivant_select)
                .label("Shape surface passivant")
                .on_change(clone!([state, ui], move |idx, _| {
                    state.borrow_mut().authoring.shape_spec.passivant =
                        shape_passivant_from_index(idx);
                    ui.bump_hud();
                }))
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );

    sections.push(shape_num_row(
        &format!("Size X / Y / Z ({unit_lbl})"),
        &ui.shape_width_x,
        &ui.shape_depth_y,
        &ui.shape_height_z,
        size_min,
        size_max,
        step,
        state,
        ui,
        false,
    ));
    sections.push(shape_num_row(
        &format!("Center X / Y / Z ({unit_lbl})"),
        &ui.shape_center_x,
        &ui.shape_center_y,
        &ui.shape_center_z,
        -center_lim,
        center_lim,
        step,
        state,
        ui,
        true,
    ));

    if shape_spec.mode == ShapeFillMode::HollowShell {
        let wall_min = match unit {
            crate::state::LengthUnit::Nanometers => 0.22_f32,
            crate::state::LengthUnit::Angstroms => 2.2_f32,
        };
        let wall_max = match unit {
            crate::state::LengthUnit::Nanometers => 3.0_f32,
            crate::state::LengthUnit::Angstroms => 30.0_f32,
        };
        let apply_wall = clone!([state, ui], move || {
            ui.apply_shape_fill_inputs(&state);
        });
        sections.push(
            hstack([
                label(format!("Wall Thickness ({unit_lbl})"))
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                number_input(&ui.shape_wall_thickness)
                    .label("Shape wall thickness")
                    .range(wall_min, wall_max)
                    .step(step)
                    .on_change(move |_| apply_wall())
                    .build()
                    .key("shape-wall-input")
                    .with_style(|s| s.width(96.0).flex_shrink(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        sections.push(
            label("Inner emerald wireframe previews the exact hollow cavity before filling.")
                .caption()
                .tertiary()
                .wrap()
                .build(),
        );
    }

    let est = shape_spec.estimate_atoms();
    let commit_label = if shape_spec.mode == ShapeFillMode::CarveFromSelected {
        "Carve Cut Selected Part"
    } else {
        "Fill Shape With Crystal"
    };
    sections.push(
        hstack([
            badge(format!("~{} atoms", format_count(est)))
                .variant(if est > 25_000 {
                    BadgeVariant::Warning
                } else {
                    BadgeVariant::Info
                })
                .build()
                .no_shrink(),
            button(commit_label)
                .variant(ButtonVariant::Primary)
                .icon(icons::BOX_SHAPE)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.commit_active_shape_fill(&state);
                }))
                .build()
                .key("simple-shape-fill-commit-btn")
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );
    sections
}

/// Builds the streamlined, contextual right-hand Inspector used when `WorkspaceProfile::Simple`
/// is active.
///
/// Expands only the currently active authoring tool (`Draw` + Quick Building Blocks, `3D Box Fill`
/// with live wall thickness, `Select`, or `Sculpt`/`Move`) so Undo/Redo, Relax, and 300 K MD stay
/// immediately visible above the fold without scrolling.
pub fn build_simple_inspector_sections(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let (
        mode,
        draw_elem,
        draw_order,
        auto_h,
        auto_relax,
        draw_erase,
        draw_stamp,
        shape_spec,
        sel_count,
        has_clip,
        undo_n,
        redo_n,
        atom_count,
        part_count,
        is_busy,
        is_relaxed,
        drc_errors,
        min_gap_a,
        unit,
        part_summaries,
        active_part_id,
    ) = {
        let st = state.borrow();
        let parts: Vec<(u16, String, bool)> = st
            .assembly
            .parts
            .iter()
            .map(|p| (p.id, p.name.clone(), st.is_part_isolated(p.id)))
            .collect();
        let active_pid = st
            .selected_part
            .or_else(|| st.assembly.parts.last().map(|p| p.id));
        (
            st.transform_gizmo_mode,
            st.authoring.draw_element,
            st.authoring.draw_bond_order,
            st.authoring.auto_passivate_h,
            st.authoring.auto_relax,
            st.authoring.draw_erase_mode,
            st.authoring.draw_fragment_stamp,
            st.authoring.shape_spec.clone(),
            st.active_edit_atoms().len(),
            st.authoring.clipboard_cluster.is_some(),
            st.undo_stack.len(),
            st.redo_stack.len(),
            st.assembly.atoms.len(),
            st.assembly.parts.len(),
            st.worker.is_busy(),
            st.is_relaxed,
            st.drc.error_count,
            st.drc.min_inter_part_clearance_angstrom,
            st.length_unit,
            parts,
            active_pid,
        )
    };

    ui.sync_shape_fill_inputs(&shape_spec, unit);
    ui.simple_auto_h_toggle.set(auto_h);
    ui.simple_auto_relax_toggle.set(auto_relax);

    let mut sections: Vec<View> = Vec::new();

    // 1. Simple Mode header card with live plain-language structure health & canvas starters
    let (health_label, health_variant) = if atom_count == 0 {
        ("Empty".to_string(), BadgeVariant::Info)
    } else if drc_errors > 0 {
        (
            format!("{drc_errors} contact issue(s)"),
            BadgeVariant::Warning,
        )
    } else if let Some(gap) = min_gap_a
        && part_count >= 2
    {
        (
            format!("Clean · {} gap", unit.format_angstrom(gap)),
            BadgeVariant::Success,
        )
    } else {
        ("No overlaps".to_string(), BadgeVariant::Success)
    };

    let mut header_rows: Vec<View> = vec![
        hstack([
            label("SIMPLE BUILDER")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            badge(format!("{} atoms", format_count(atom_count)))
                .variant(BadgeVariant::Info)
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack({
            let mut row: Vec<View> = vec![
                badge(health_label)
                    .variant(health_variant)
                    .build()
                    .key("simple-health-badge")
                    .no_shrink(),
            ];
            if drc_errors > 0 && part_count >= 2 {
                row.push(
                    button("Snap Clear")
                        .variant(ButtonVariant::Secondary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            let res = {
                                let mut st = state.borrow_mut();
                                let pid = st
                                    .selected_part
                                    .or_else(|| st.assembly.parts.last().map(|p| p.id))
                                    .unwrap_or(0);
                                st.visual_snap_part_to_clearance(pid, 3.40)
                            };
                            match res {
                                Ok((desc, toml)) => {
                                    if !toml.is_empty() {
                                        ui.sync_recipe_editor_text(&toml);
                                    }
                                    let _ = ui.toasts.success(desc);
                                }
                                Err(err) => {
                                    let _ = ui.toasts.error(err);
                                }
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("simple-snap-clear-btn")
                        .no_shrink(),
                );
            }
            row
        })
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        hstack([
            Tooltip::new("Start a blank 0-atom canvas and click anywhere to drop your first atom")
                .trigger(
                    button("Empty Canvas")
                        .variant(ButtonVariant::Secondary)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.start_empty_freehand_canvas(&state);
                        }))
                        .build()
                        .key("simple-empty-canvas-btn"),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            Tooltip::new("Start from a clean tetrahedral methane (CH₄) seed ready to grow")
                .trigger(
                    button("CH₄ Seed")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::PLUS)
                        .disabled(is_busy)
                        .on_click(clone!([state, ui], move || {
                            ui.start_freehand_seed_canvas(&state);
                        }))
                        .build()
                        .key("simple-ch4-seed-btn"),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    ];
    if part_summaries.len() >= 2 {
        let active_idx = active_part_id
            .and_then(|pid| part_summaries.iter().position(|(id, _, _)| *id == pid))
            .unwrap_or(0);
        let (cur_pid, ref cur_name, is_isolated) = part_summaries[active_idx];
        let next_idx = (active_idx + 1) % part_summaries.len();
        let next_pid = part_summaries[next_idx].0;
        let next_name = part_summaries[next_idx].1.clone();
        header_rows.push(
            hstack([
                label("Active part")
                    .caption()
                    .secondary()
                    .build()
                    .no_shrink(),
                Tooltip::new(format!(
                    "Currently targeting '{cur_name}'. Click to cycle to '{next_name}'."
                ))
                .trigger(
                    button(format!(
                        "{cur_name} ({}/{})",
                        active_idx + 1,
                        part_summaries.len()
                    ))
                    .variant(ButtonVariant::Ghost)
                    .on_click(clone!([state, ui], move || {
                        {
                            let mut st = state.borrow_mut();
                            st.selected_part = Some(next_pid);
                            st.gpu_dirty = true;
                        }
                        ui.sync_selected_part_inputs(&state.borrow());
                        ui.bump_scene();
                    }))
                    .build()
                    .key("simple-active-part-cycle-btn")
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                Tooltip::new(if is_isolated {
                    "Show all parts"
                } else {
                    "Solo this part (hide others)"
                })
                .trigger(
                    button(if is_isolated { "Show All" } else { "Solo" })
                        .variant(ButtonVariant::Ghost)
                        .active(is_isolated)
                        .on_click(clone!([state, ui], move || {
                            let msg = state.borrow_mut().toggle_isolate_part(cur_pid);
                            let _ = ui.toasts.info(msg);
                            ui.bump_scene();
                        }))
                        .build()
                        .no_shrink(),
                )
                .build()
                .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }
    let starter_card = vstack(header_rows.drain(..))
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("simple-builder-header-card")
        .fill_width()
        .with_style(move |s| {
            s.background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
        });
    sections.push(starter_card);

    // 2. Compact 4-way active-tool SegmentedControl
    let tool_sel = match mode {
        TransformGizmoMode::Draw => Some(0),
        TransformGizmoMode::ShapeFill => Some(1),
        TransformGizmoMode::BoxSelect => Some(2),
        TransformGizmoMode::Sculpt | TransformGizmoMode::Translate | TransformGizmoMode::Rotate => {
            Some(3)
        }
        TransformGizmoMode::Off => None,
    };
    let tool_tabs = segmented_control_controlled(
        &["Draw", "Box", "Select", "Sculpt"],
        tool_sel,
        clone!([state, ui], move |idx| {
            let next = match idx {
                1 => TransformGizmoMode::ShapeFill,
                2 => TransformGizmoMode::BoxSelect,
                3 => TransformGizmoMode::Sculpt,
                _ => TransformGizmoMode::Draw,
            };
            state.borrow_mut().activate_transform_gizmo_mode(next);
            ui.bump_scene();
        }),
    )
    .full_width(true)
    .key("simple-tool-segmented")
    .label("Simple builder tool")
    .build()
    .fill_width();
    sections.push(tool_tabs);
    sections.push(divider().build());

    // 3. Contextual tool panel — expands only the currently active authoring workflow
    match mode {
        TransformGizmoMode::ShapeFill => {
            sections.extend(build_shape_fill_inspector_card(state, ui));
        }
        TransformGizmoMode::BoxSelect => {
            sections.push(
                hstack([
                    label("SELECT & CLUSTER")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    badge(format!("{sel_count} selected"))
                        .variant(if sel_count > 0 {
                            BadgeVariant::Success
                        } else {
                            BadgeVariant::Info
                        })
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                label("Drag a rectangle in the viewport to select atoms, or double-click any atom to select its whole molecule.")
                    .caption()
                    .secondary()
                    .wrap()
                    .build(),
            );
            sections.push(
                hstack([
                    button("Copy")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::COPY)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.copy_selected_cluster(&state);
                        }))
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    button("Paste")
                        .variant(ButtonVariant::Secondary)
                        .disabled(!has_clip)
                        .on_click(clone!([state, ui], move || {
                            ui.paste_clipboard_cluster(&state);
                        }))
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    button("Duplicate")
                        .variant(ButtonVariant::Ghost)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.duplicate_selected_cluster(&state);
                        }))
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
            sections.push(
                hstack([
                    button("Split Into Part")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::SPLIT_PART)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.split_selected_cluster_to_part(&state);
                        }))
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    button("Delete")
                        .variant(ButtonVariant::Danger)
                        .icon(icons::TRASH)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            ui.delete_selected_atoms(&state);
                        }))
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                ])
                .gap(Space::Xs)
                .build()
                .fill_width(),
            );
        }
        TransformGizmoMode::Sculpt | TransformGizmoMode::Translate | TransformGizmoMode::Rotate => {
            sections.push(label("SCULPT & POSITION").caption().secondary().build());
            sections.push(
                label("Drag any atom directly in Sculpt mode with live local physics, or switch to Move / Rotate to reposition whole parts.")
                    .caption()
                    .secondary()
                    .wrap()
                    .build(),
            );
            let sculpt_sel = match mode {
                TransformGizmoMode::Sculpt => Some(0),
                TransformGizmoMode::Translate => Some(1),
                TransformGizmoMode::Rotate => Some(2),
                _ => None,
            };
            sections.push(
                segmented_control_controlled(
                    &["Sculpt", "Move", "Rotate"],
                    sculpt_sel,
                    clone!([state, ui], move |idx| {
                        let next = match idx {
                            1 => TransformGizmoMode::Translate,
                            2 => TransformGizmoMode::Rotate,
                            _ => TransformGizmoMode::Sculpt,
                        };
                        state.borrow_mut().activate_transform_gizmo_mode(next);
                        ui.bump_scene();
                    }),
                )
                .icons([icons::SCULPT, icons::AXIS, icons::ROTATE_CW])
                .full_width(true)
                .key("simple-sculpt-mode-segmented")
                .label("Sculpt or transform tool")
                .build()
                .fill_width(),
            );
            if part_count >= 2 {
                sections.push(
                    button(format!(
                        "Snap Part to {} Contact",
                        unit.format_angstrom(3.40)
                    ))
                    .variant(ButtonVariant::Secondary)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let res = {
                            let mut st = state.borrow_mut();
                            let pid = st
                                .selected_part
                                .or_else(|| st.assembly.parts.last().map(|p| p.id))
                                .unwrap_or(0);
                            st.visual_snap_part_to_clearance(pid, 3.40)
                        };
                        match res {
                            Ok((desc, toml)) => {
                                if !toml.is_empty() {
                                    ui.sync_recipe_editor_text(&toml);
                                }
                                let _ = ui.toasts.success(desc);
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
                );
            }
        }
        TransformGizmoMode::Off => {
            sections.push(label("ORBIT & INSPECT").caption().secondary().build());
            sections.push(
                label("Drag to orbit the 3D view, Shift+Drag to pan, Scroll to zoom, or pick a building tool above to draw atoms and shapes.")
                    .caption()
                    .secondary()
                    .wrap()
                    .build(),
            );
            sections.push(
                button(crate::keybindings::label_with_shortcut(
                    "Resume Freehand Draw",
                    &ui.actions,
                    crate::keybindings::TOOL_DRAW,
                ))
                .variant(ButtonVariant::Secondary)
                .icon(icons::PENCIL_DRAW)
                .on_click(clone!([state, ui], move || {
                    state
                        .borrow_mut()
                        .activate_transform_gizmo_mode(TransformGizmoMode::Draw);
                    ui.bump_scene();
                }))
                .build()
                .key("simple-resume-draw-btn")
                .fill_width(),
            );
        }
        TransformGizmoMode::Draw => {
            sections.push(
                hstack([
                    label("FREEHAND ATOMS & BONDS")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    button(if draw_erase { "Erasing" } else { "Erase" })
                        .variant(if draw_erase {
                            ButtonVariant::Danger
                        } else {
                            ButtonVariant::Ghost
                        })
                        .icon(icons::TRASH)
                        .active(draw_erase)
                        .on_click(clone!([state, ui], move || {
                            {
                                let mut st = state.borrow_mut();
                                st.authoring.draw_erase_mode = !st.authoring.draw_erase_mode;
                                if st.authoring.draw_erase_mode {
                                    st.authoring.draw_fragment_stamp = None;
                                }
                                st.activate_transform_gizmo_mode(TransformGizmoMode::Draw);
                            }
                            ui.bump_scene();
                        }))
                        .build()
                        .key("simple-draw-erase-btn")
                        .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            let make_elem_btn = |el: Element, sym: &'static str| {
                let active = !draw_erase && draw_stamp.is_none() && draw_elem == el;
                let tip = format!("Place {} ({sym}) atoms", el.display_name());
                Tooltip::new(tip)
                    .trigger(
                        button(sym)
                            .variant(if active {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            })
                            .active(active)
                            .on_click(clone!([state, ui], move || {
                                {
                                    let mut st = state.borrow_mut();
                                    st.authoring.draw_element = el;
                                    st.authoring.draw_erase_mode = false;
                                    st.authoring.draw_fragment_stamp = None;
                                    st.activate_transform_gizmo_mode(TransformGizmoMode::Draw);
                                }
                                ui.bump_scene();
                            }))
                            .build()
                            .with_style(|s| s.flex(1.0).min_width(0.0)),
                    )
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0))
            };
            let elem_row_1: Vec<View> = DRAW_ELEMENT_PALETTE[..4]
                .iter()
                .map(|&(el, sym)| make_elem_btn(el, sym))
                .collect();
            let elem_row_2: Vec<View> = DRAW_ELEMENT_PALETTE[4..]
                .iter()
                .map(|&(el, sym)| make_elem_btn(el, sym))
                .collect();
            sections.push(hstack(elem_row_1).gap(Space::Xs).build().fill_width());
            sections.push(hstack(elem_row_2).gap(Space::Xs).build().fill_width());

            let bond_sel = if draw_erase {
                None
            } else {
                Some(match draw_order {
                    BondOrder::Single | BondOrder::Reconstructed => 0,
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    BondOrder::Aromatic => 1,
                })
            };
            let bond_row = hstack([
                label("Bond").caption().secondary().build().no_shrink(),
                segmented_control_controlled(
                    &["Single", "Double", "Triple"],
                    bond_sel,
                    clone!([state, ui], move |idx| {
                        let ord = match idx {
                            1 => BondOrder::Double,
                            2 => BondOrder::Triple,
                            _ => BondOrder::Single,
                        };
                        let mut st = state.borrow_mut();
                        st.authoring.draw_bond_order = ord;
                        st.authoring.draw_erase_mode = false;
                        drop(st);
                        ui.bump_hud();
                    }),
                )
                .full_width(true)
                .key("simple-bond-order-segmented")
                .label("Bond order")
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width();
            sections.push(bond_row);

            sections.push(
                hstack([
                    label("Auto-cap open bonds with H")
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.simple_auto_h_toggle, "")
                        .a11y_label("Auto-cap open bonds with H")
                        .on_change(clone!([state, ui], move |v| {
                            state.borrow_mut().authoring.auto_passivate_h = v;
                            ui.bump_hud();
                        }))
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                hstack([
                    label("Auto-relax placed atoms")
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.simple_auto_relax_toggle, "")
                        .a11y_label("Auto-relax placed atoms")
                        .on_change(clone!([state, ui], move |v| {
                            state.borrow_mut().authoring.auto_relax = v;
                            ui.bump_hud();
                        }))
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );

            // Quick Building Block Stamps — 1-click molecular fragments bridging atoms <-> crystals
            sections.push(divider().build());
            let mut stamps_hdr: Vec<View> = vec![
                label("QUICK BUILDING BLOCKS")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            ];
            if draw_stamp.is_some() {
                stamps_hdr.push(
                    button("Cancel Stamp")
                        .variant(ButtonVariant::Ghost)
                        .on_click(clone!([state, ui], move || {
                            let mut st = state.borrow_mut();
                            st.authoring.draw_fragment_stamp = None;
                            st.gpu_dirty = true;
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("simple-cancel-stamp-btn")
                        .no_shrink(),
                );
            } else {
                stamps_hdr.push(
                    label("1-click graft")
                        .caption()
                        .tertiary()
                        .build()
                        .no_shrink(),
                );
            }
            sections.push(
                hstack(stamps_hdr)
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
            );
            for chunk in SIMPLE_FRAGMENT_STAMPS.chunks(2) {
                let row_btns: Vec<View> = chunk
                    .iter()
                    .map(|&(motif, short_lbl)| {
                        let active = draw_stamp == Some(motif) && !draw_erase;
                        Tooltip::new(format!(
                            "{} — {} (grafts immediately onto your structure or empty canvas)",
                            motif.display_name(),
                            motif.summary()
                        ))
                        .trigger(
                            button(short_lbl)
                                .variant(if active {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                })
                                .active(active)
                                .disabled(is_busy)
                                .on_click(clone!([state, ui], move || {
                                    ui.stamp_quick_fragment_in_simple(motif, &state);
                                }))
                                .build()
                                .key(format!("simple-stamp-{short_lbl}")),
                        )
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0))
                    })
                    .collect();
                sections.push(hstack(row_btns).gap(Space::Xs).build().fill_width());
            }
        }
    }

    // 4. Always-visible bottom strip: Undo/Redo, Physics, and Mode Switch
    sections.push(divider().build());
    sections.push(
        hstack([
            button(format!("Undo ({undo_n})"))
                .variant(ButtonVariant::Ghost)
                .icon(icons::UNDO)
                .disabled(undo_n == 0)
                .on_click(clone!([state, ui], move || {
                    ui.undo_and_sync(&state);
                }))
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            button(format!("Redo ({redo_n})"))
                .variant(ButtonVariant::Ghost)
                .icon(icons::REDO)
                .disabled(redo_n == 0)
                .on_click(clone!([state, ui], move || {
                    ui.redo_and_sync(&state);
                }))
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );
    sections.push(
        hstack([
            Tooltip::new("Run fast GPU energy minimization (FIRE) to relax strained bonds")
                .trigger(
                    button(if is_relaxed {
                        "Settled"
                    } else {
                        "Settle Atoms"
                    })
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::RELAX)
                    .disabled(is_busy || atom_count == 0)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_relax();
                        ui.bump_scene();
                    }))
                    .build(),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            Tooltip::new("Run a short 300 K room-temperature molecular dynamics simulation to check stability")
                .trigger(
                    button("Thermal Test")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::THERMOMETER)
                        .disabled(is_busy || atom_count == 0)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().request_thermal_md();
                            ui.bump_scene();
                        }))
                        .build(),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );
    sections.push(
        hstack([
            button("New Machine…")
                .variant(ButtonVariant::Ghost)
                .icon(icons::PLUS)
                .on_click(clone!([state, ui], move || {
                    ui.open_new_machine_dialog(&state);
                }))
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            button("Pro Mode")
                .variant(ButtonVariant::Ghost)
                .icon(icons::SETTINGS)
                .on_click(clone!([state, ui], move || {
                    ui.set_workspace_profile(WorkspaceProfile::Full, &state);
                }))
                .build()
                .key("simple-switch-to-full-btn")
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    );

    let _ = NewMachineTemplate::FreehandSeed;
    sections
}

#[allow(clippy::too_many_arguments)]
fn shape_num_row(
    caption: &str,
    nx: &NumberInputState,
    ny: &NumberInputState,
    nz: &NumberInputState,
    min: f32,
    max: f32,
    step: f32,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    is_center: bool,
) -> View {
    let apply = clone!([state, ui], move || {
        ui.apply_shape_fill_inputs(&state);
    });
    vstack([
        label(caption).caption().secondary().build(),
        hstack([
            number_input(nx)
                .label(format!("{caption} X"))
                .range(min, max)
                .step(step)
                .on_change(clone!([apply], move |_| apply()))
                .build()
                .key(if is_center {
                    "shape-cx-input"
                } else {
                    "shape-sx-input"
                })
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            number_input(ny)
                .label(format!("{caption} Y"))
                .range(min, max)
                .step(step)
                .on_change(clone!([apply], move |_| apply()))
                .build()
                .key(if is_center {
                    "shape-cy-input"
                } else {
                    "shape-sy-input"
                })
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            number_input(nz)
                .label(format!("{caption} Z"))
                .range(min, max)
                .step(step)
                .on_change(clone!([apply], move |_| apply()))
                .build()
                .key(if is_center {
                    "shape-cz-input"
                } else {
                    "shape-sz-input"
                })
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width(),
    ])
    .gap(Space::Px(2.0))
    .build()
    .fill_width()
}

//! Keyboard Shortcuts directory modal (`Help → Keyboard Shortcuts…`, `⌘/`, or `?`).

use lumina::{AlignItems, FontWeight, Key, Modifier, Radius, Shortcut, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{ControlSize, dialog_shell, scroll_view, with_control_size};

use crate::state::WorkbenchUi;

/// Builds the Keyboard Shortcuts directory modal when `ui.shortcuts_open` is `true`.
pub fn build_shortcuts_modal(ui: &WorkbenchUi) -> Option<View> {
    if !ui.shortcuts_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.shortcuts_open)
        .key("shortcuts-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(clone!([ui], move || {
            ui.shortcuts_open.set(false);
        }))
        .content(clone!([ui], move || build_shortcuts_shell(&ui)))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` view for the Keyboard Shortcuts directory (exposed for headless tests).
pub fn build_shortcuts_shell(ui: &WorkbenchUi) -> View {
    let sc_cmd_palette = Shortcut::new(Modifier::Primary, Key::K).display();
    let sc_new_machine = Shortcut::new(Modifier::Primary, Key::N).display();
    let sc_save_proj = Shortcut::new(Modifier::Primary, Key::S).display();
    let sc_save_proj_as =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::S).display();
    let sc_open_proj =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::O).display();
    let sc_open = Shortcut::open().display();
    let sc_recipe_ed =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::R).display();
    let sc_recipe_build = Shortcut::new(Modifier::Primary, Key::Enter).display();
    let sc_import =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::I).display();
    let sc_traj = Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::T).display();
    let sc_compare_rel =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::L).display();
    let sc_review_pkg =
        Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::P).display();
    let sc_export = Shortcut::new(Modifier::Primary, Key::E).display();
    let sc_prefs = Shortcut::new(Modifier::Primary, Key::Comma).display();
    let sc_help = Shortcut::new(Modifier::Primary, Key::Slash).display();
    let sc_undo = Shortcut::undo().display();
    let sc_redo = Shortcut::redo().display();
    let sc_copy = Shortcut::new(Modifier::Primary, Key::C).display();
    let sc_paste = Shortcut::new(Modifier::Primary, Key::V).display();
    let sc_dup = Shortcut::new(Modifier::Primary, Key::D).display();
    let sc_cluster_ops = format!("{sc_copy} / {sc_paste} / {sc_dup}");

    let body = with_control_size(ControlSize::Small, || {
        let viewport_section = shortcut_group(
            "VIEWPORT & GIZMOS",
            &[
                ("Open universal Command Palette", &sc_cmd_palette),
                (
                    "Right-click 3D part menu (Isolate/Focus/Edit)",
                    "Right-Click",
                ),
                ("Fit camera to assembly", "R"),
                ("Toggle 3D move part gizmo", "W"),
                ("Toggle 3D rotate part gizmo", "E"),
                ("Toggle mate axis gizmo", "G"),
                ("Toggle 3D caliper mode", "C"),
                ("Toggle analysis drawer", "D"),
                ("Orbit camera", "Drag"),
                ("Pan camera", "Shift + Drag  or  Right-Drag"),
                ("Zoom camera (cursor-anchored)", "Scroll / Pinch"),
                ("Focus & zoom into atom", "Double-Click"),
                ("Pick atom", "Click"),
                ("Append atom to 3D caliper", "Shift + Click"),
            ],
        );

        let files_section = shortcut_group(
            "FILES & DIALOGS",
            &[
                ("New nanomechanical machine", &sc_new_machine),
                ("Save project bundle", &sc_save_proj),
                ("Save project bundle as…", &sc_save_proj_as),
                ("Open project bundle", &sc_open_proj),
                ("Open assembly recipe", &sc_open),
                ("Open live recipe editor", &sc_recipe_ed),
                ("Build & load recipe (in editor)", &sc_recipe_build),
                ("Import atomic structure", &sc_import),
                ("Load trajectory", &sc_traj),
                ("Compare relaxed LAMMPS/SAMSON file", &sc_compare_rel),
                ("Export engineering review package", &sc_review_pkg),
                ("Export deck or topology", &sc_export),
                ("Studio still & turntable capture", "F9"),
                ("Open preferences", &sc_prefs),
                ("Keyboard shortcuts directory", &format!("{sc_help}  or  ?")),
            ],
        );

        let edit_section = shortcut_group(
            "FREEHAND, BOX FILL & EDITING",
            &[
                ("Freehand atom & bond draw", "A"),
                (
                    "Erase hovered atom in Draw mode",
                    "Alt/Option + Click  or  Backspace",
                ),
                ("3D Box / Shape crystal fill", "B"),
                ("Commit active 3D Box / Shape fill", "Enter"),
                ("2D drag box / marquee select", "Q"),
                ("Live FIRE atomic sculpt", "S"),
                ("Copy / Paste / Duplicate cluster", &sc_cluster_ops),
                ("Undo last atomic edit", &format!("{sc_undo}  or  Z")),
                ("Redo last atomic edit", &format!("{sc_redo}  or  Y")),
                ("Dismiss modal or clear selection", "Esc"),
            ],
        );

        let physics_section = shortcut_group(
            "PHYSICS & SIMULATION",
            &[
                ("Play / Pause simulation or trajectory", "Space"),
                ("Relax geometry (FIRE)", "F"),
                ("Run 300 K thermal dynamics (MD)", "M"),
            ],
        );

        let left_col = vstack([viewport_section])
            .gap(Space::Md)
            .build()
            .with_style(|s| s.flex(1.0).min_width(0.0));

        let right_col = vstack([
            files_section,
            divider().build(),
            edit_section,
            divider().build(),
            physics_section,
        ])
        .gap(Space::Md)
        .build()
        .with_style(|s| s.flex(1.0).min_width(0.0));

        let grid = hstack([left_col, right_col])
            .gap(Space::Lg)
            .align(AlignItems::Start)
            .build()
            .fill_width()
            .with_style(|s| s.padding_right(Space::Md))
            .key("shortcuts-directory-grid");

        scroll_view(grid)
            .controller(&ui.shortcuts_scroll)
            .key_prefix("shortcuts-scroll")
            .fill()
            .build()
    });

    dialog_shell("Keyboard Shortcuts", body)
        .subtitle("Viewport navigation, direct atomic editing, physics solvers, and menu commands.")
        .body_padding(Space::Md)
        .size(680.0, 500.0)
        .confirm_label("Done")
        .on_confirm(clone!([ui], move || {
            ui.shortcuts_open.set(false);
        }))
        .build()
}

fn shortcut_group(heading: &str, rows: &[(&str, &str)]) -> View {
    let mut children = Vec::with_capacity(rows.len() + 1);
    children.push(label(heading).caption().secondary().build());
    for &(action, binding) in rows {
        children.push(shortcut_row(action, binding));
    }
    vstack(children).gap(Space::Xs).build().fill_width()
}

fn shortcut_row(action: &str, binding: &str) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let badge = View::new()
        .with_style(move |s| {
            s.padding_vh(Space::Px(2.0), Space::Px(8.0))
                .background(tc.surface_elevated)
                .border(1.0, tc.border)
                .corner_radius(Radius::Sm)
                .flex_shrink(0.0)
        })
        .child(label(binding).caption().weight(FontWeight::Medium).build());

    hstack([
        label(action)
            .caption()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        badge,
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

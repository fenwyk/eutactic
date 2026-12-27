//! Preferences modal built with `lumina-ui`'s `dialog_shell` and cancel-safe snapshots.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, dialog_shell, scroll_view, select_with_state, toggle,
    with_control_size,
};

use crate::preferences::{MateGizmoMode, UserPreferences};
use crate::renderer::RenderStyle;
use crate::state::{ForceModelKind, WorkbenchState, WorkbenchUi};

const UNIT_OPTIONS: &[&str] = &["Nanometers (nm)", "Ångströms (Å)"];

const STYLE_OPTIONS: &[&str] = &[
    RenderStyle::SpaceFilling.display_name(),
    RenderStyle::BallAndStick.display_name(),
    RenderStyle::CovalentLattice.display_name(),
];

const FORCE_MODEL_DEFAULT_OPTIONS: &[&str] = &[
    ForceModelKind::UffBaseline.display_name(),
    ForceModelKind::BundledAireboDelta.display_name(),
    ForceModelKind::BundledDftHeteroDelta.display_name(),
];

/// Builds the Preferences modal overlay when `ui.prefs_open` is `true`.
pub fn build_preferences_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.prefs_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.prefs_open)
        .key("prefs-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_preferences_dialog(&state);
        }))
        .content(clone!([state, ui], move || {
            build_preferences_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` view for the Preferences modal (exposed for headless tests).
pub fn build_preferences_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let storage_hint = UserPreferences::storage_location_hint();

    let body = with_control_size(ControlSize::Small, || {
        let appearance_rows = vstack([
            section_heading("APPEARANCE & UNITS"),
            toggle_row("Dark appearance", &ui.prefs_dark_toggle),
            select_row(
                "Display units",
                UNIT_OPTIONS,
                &ui.prefs_unit_select,
                "prefs-unit-select",
            ),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let viewport_rows = vstack([
            section_heading("VIEWPORT & GIZMOS"),
            select_row(
                "Default render style",
                STYLE_OPTIONS,
                &ui.prefs_style_select,
                "prefs-style-select",
            ),
            select_row(
                "Mate axis gizmo",
                MateGizmoMode::LABELS,
                &ui.prefs_gizmo_select,
                "prefs-gizmo-select",
            ),
            toggle_row(
                "Show cutaway plane frame while slicing",
                &ui.prefs_cut_frame_toggle,
            ),
            toggle_row("Hide surface hydrogens by default", &ui.prefs_hide_h_toggle),
            toggle_row(
                "Slice housing parts only by default",
                &ui.prefs_cut_housing_toggle,
            ),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let solver_rows = vstack([
            section_heading("SOLVER DEFAULTS"),
            select_row(
                "Default force model",
                FORCE_MODEL_DEFAULT_OPTIONS,
                &ui.prefs_force_select,
                "prefs-force-select",
            ),
            label(format!("Saved to {storage_hint}"))
                .caption()
                .secondary()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let content = vstack([
            appearance_rows,
            divider().build(),
            viewport_rows,
            divider().build(),
            solver_rows,
        ])
        .gap(Space::Md)
        .build()
        .fill_width()
        .with_style(|s| s.padding_right(Space::Md));

        scroll_view(content)
            .controller(&ui.prefs_scroll)
            .key_prefix("prefs-scroll")
            .fill()
            .build()
    });

    let reset_btn = button("Reset Defaults")
        .variant(ButtonVariant::Ghost)
        .on_click(clone!([ui], move || {
            ui.reset_preferences_draft();
        }))
        .build()
        .key("prefs-reset-btn");

    dialog_shell("Preferences", body)
        .subtitle("Configure default appearance, 3D gizmos, units, and physics behavior.")
        .body_padding(Space::Md)
        .size(560.0, 544.0)
        .footer_leading(reset_btn)
        .cancel_label("Cancel")
        .confirm_label("Save")
        .on_cancel(clone!([state, ui], move || {
            ui.cancel_preferences_dialog(&state);
        }))
        .on_confirm(clone!([state, ui], move || {
            ui.save_preferences_dialog(&state);
        }))
        .build()
}

fn section_heading(text: &str) -> View {
    label(text).caption().secondary().build()
}

fn toggle_row(caption: &str, sig: &lumina::Signal<bool>) -> View {
    hstack([
        label(caption)
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        toggle(sig, "").build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn select_row(
    caption: &str,
    options: &[&str],
    sel: &lumina_ui::widgets::SelectState,
    key: &'static str,
) -> View {
    hstack([
        label(caption)
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        select_with_state(options, sel)
            .build()
            .with_style(|s| s.width(230.0))
            .key(key),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

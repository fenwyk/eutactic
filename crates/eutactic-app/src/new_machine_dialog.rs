//! New Nanomechanical Machine starter wizard (`File → New Machine…`, `⌘N`).
//!
//! Lets engineers start cleanly from 5 DRC-verified nanomechanical machine templates across
//! kinds and scales (`Blank Diamond Block`, `Rotary Sleeve Bearing`, `Meshing Spur Gear Train`,
//! `Compliant Flexure Stage`, `Telescoping CNT Actuator`) as an editable `.eutactic.toml` recipe.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::NewMachineTemplate;
use lumina::{AlignItems, Radius, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ControlSize, badge, dialog_shell, interactive_surface, scroll_view, text_input,
    with_control_size,
};

use crate::recipe_editor::RecipeCompileStatus;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Builds the New Machine starter wizard modal when `ui.new_machine_open` is `true`.
pub fn build_new_machine_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.new_machine_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.new_machine_open)
        .key("new-machine-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([ui], move || {
            ui.new_machine_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_new_machine_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for `File → New Machine…` (exposed for headless tests).
pub fn build_new_machine_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let sel_idx = ui.new_machine_template.get();

    let body = with_control_size(ControlSize::Small, || {
        let name_row = vstack([
            label("PROJECT NAME (OPTIONAL)")
                .caption()
                .secondary()
                .build(),
            text_input(&ui.new_machine_name)
                .label("Project name (optional)")
                .placeholder("Defaults to starter template name")
                .build()
                .key("new-machine-name-input")
                .fill_width(),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        let empty_canvas_idx = NewMachineTemplate::ALL.len();
        let mut cards: Vec<View> = Vec::with_capacity(NewMachineTemplate::ALL.len() + 1);
        for (idx, tmpl) in NewMachineTemplate::ALL.iter().enumerate() {
            let is_selected = idx == sel_idx;
            let border_col = if is_selected { tc.primary } else { tc.border };
            let bg_col = if is_selected {
                tc.primary.with_alpha(0.14)
            } else {
                tc.surface_elevated
            };
            let mut title_items = vec![label(tmpl.display_name()).body().build(), spacer().build()];
            if is_selected {
                title_items.push(
                    badge("Selected")
                        .variant(BadgeVariant::Info)
                        .build()
                        .no_shrink(),
                );
            }
            let card_inner = vstack([
                hstack(title_items)
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                label(tmpl.summary()).caption().secondary().build(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width()
            .with_style(move |s| {
                s.background(bg_col)
                    .border(1.0, border_col)
                    .corner_radius(Radius::Sm)
                    .min_height(48.0)
                    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
            });

            cards.push(
                interactive_surface(card_inner)
                    .key(format!("new-machine-card-{idx}"))
                    .role(Role::Button)
                    .label(tmpl.display_name())
                    .selected(is_selected)
                    .on_click(clone!([ui], move || {
                        ui.new_machine_template.set(idx);
                    }))
                    .build()
                    .fill_width(),
            );
        }

        // Empty Freehand Canvas starter option so beginners & pros can start blank from ⌘N too.
        {
            let is_selected = sel_idx == empty_canvas_idx;
            let border_col = if is_selected { tc.primary } else { tc.border };
            let bg_col = if is_selected {
                tc.primary.with_alpha(0.14)
            } else {
                tc.surface_elevated
            };
            let mut title_items = vec![
                label("Empty Freehand Canvas").body().build(),
                spacer().build(),
            ];
            if is_selected {
                title_items.push(
                    badge("Selected")
                        .variant(BadgeVariant::Info)
                        .build()
                        .no_shrink(),
                );
            }
            let card_inner = vstack([
                hstack(title_items)
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                label("Blank 0-atom sandbox ready for click-to-drop atoms, fragment stamps, or 3D Box Fill.")
                    .caption()
                    .secondary()
                    .wrap()
                    .build(),
            ])
            .gap(Space::Xs)
            .build()
            .fill_width()
            .with_style(move |s| {
                s.background(bg_col)
                    .border(1.0, border_col)
                    .corner_radius(Radius::Sm)
                    .min_height(48.0)
                    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
            });

            cards.push(
                interactive_surface(card_inner)
                    .key("new-machine-card-empty-canvas")
                    .role(Role::Button)
                    .label("Empty Freehand Canvas")
                    .selected(is_selected)
                    .on_click(clone!([ui], move || {
                        ui.new_machine_template.set(empty_canvas_idx);
                    }))
                    .build()
                    .fill_width(),
            );
        }

        let content = vstack([
            name_row,
            label("CHOOSE MACHINE ARCHITECTURE")
                .caption()
                .secondary()
                .build(),
            vstack(cards).gap(Space::Xs).build().fill_width(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width()
        .with_style(|s| s.padding_right(Space::Md))
        .key("new-machine-wizard-body");

        scroll_view(content)
            .controller(&ui.new_machine_scroll)
            .key_prefix("new-machine-scroll")
            .fill()
            .build()
    });

    let (dlg_w, dlg_h) = crate::theme::clamped_dialog_size(560.0, 504.0, 760.0, 680.0);
    dialog_shell("New Nanomechanical Machine", body)
        .subtitle(
            "Start an editable parametric assembly recipe ready for visual CAD, DRC, and simulation.",
        )
        .body_padding(Space::Md)
        .size(dlg_w, dlg_h)
        .confirm_label("Create Machine")
        .cancel_label("Cancel")
        .on_cancel(clone!([ui], move || {
            ui.new_machine_open.set(false);
        }))
        .on_confirm(clone!([state, ui], move || {
            let sel = ui.new_machine_template.get_untracked();
            if sel == NewMachineTemplate::ALL.len() {
                state.borrow_mut().start_empty_freehand_canvas();
                ui.preset_select.selected_signal().set(None);
                ui.style_select.selected_signal().set(Some(1));
                ui.sync_selected_part_inputs(&state.borrow());
                ui.new_machine_open.set(false);
                let _ = ui.toasts.info(
                    "Started empty canvas — click to drop an atom or use 3D Box Fill (B).",
                );
                ui.bump_scene();
                return;
            }
            let tmpl = NewMachineTemplate::from_index(sel);
            let custom = ui.new_machine_name.get_untracked();
            let custom_opt = (!custom.trim().is_empty()).then_some(custom.as_str());
            let res = state.borrow_mut().create_new_machine(tmpl, custom_opt);
            match res {
                Ok((name, toml)) => {
                    ui.preset_select.selected_signal().set(None);
                    ui.sync_recipe_editor_text(&toml);
                    if let Some(ref rec) = state.borrow().active_recipe {
                        ui.sync_recipe_param_inputs(rec);
                    }
                    ui.sync_selected_part_inputs(&state.borrow());
                    ui.recipe_editor_status
                        .set(RecipeCompileStatus::Success(format!("Created {name}")));
                    ui.new_machine_open.set(false);
                    let _ = ui.toasts.success(format!("Created editable machine '{name}'."));
                }
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
            ui.bump_scene();
        }))
        .build()
}

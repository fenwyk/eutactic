//! Interactive Keyboard Shortcuts editor modal (`Help → Keyboard Shortcuts…`, `⌘/`, or `?`).
//!
//! Displays every remappable workbench command from the shared [`ActionRegistry`] alongside
//! read-only 3D pointer/trackpad gestures. Clicking any shortcut badge enters live capture
//! mode, validates against OS-reserved chords and existing bindings (offering one-click
//! reassignment/swap on collisions), and persists overrides to `keybindings.json` on desktop
//! or `localStorage` on `wasm32`.

use std::rc::Rc;

use lumina::{
    AlignItems, CursorStyle, EventResult, FontWeight, Key, KeyEvent, Modifiers, Overflow,
    PointerEvent, Radius, Role, Shortcut, Signal, Space, Style, StyleOverride, View, clone,
};
use lumina_ui::layout::{columns, divider, hstack, label, vstack};
use lumina_ui::overlay::{ContextMenuRegistration, Modal, OverlayRegistration, Tooltip};
use lumina_ui::theme::{ThemeColors, ThemeContext};
use lumina_ui::widgets::{
    AlertVariant, ButtonVariant, ControlSize, TextFieldState, ToastHost, alert, button,
    dialog_shell, empty_state, icon_button, menu, menu_item, scroll_view, text_input,
    with_control_size,
};
use lumina_ui::{ActionBinding, ActionId, ActionRegistry};

use crate::icons;
use crate::keybindings::{self, BindingConflict};
use crate::state::WorkbenchUi;

/// Inline feedback banner shown inside the Keyboard Shortcuts editor during or after capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureFeedback {
    /// Another action already holds `proposed` — prompts for `[Swap]` / `[Cancel]`.
    Collision {
        /// Action currently being remapped.
        target: ActionId,
        /// Newly pressed shortcut chord.
        proposed: Shortcut,
        /// Action currently holding `proposed`.
        colliding_id: ActionId,
        /// Plain-language display name of the colliding action.
        colliding_name: String,
        /// Whether the collision hit an alternate default binding rather than the primary one.
        is_alternate: bool,
        /// Optional soft advisory message (e.g. modifier subset overlap).
        notice: Option<String>,
    },
    /// OS-reserved shortcut rejected; stays in capture mode.
    Error {
        /// Action currently being remapped.
        target: ActionId,
        /// Plain-language reason the chord cannot be bound.
        message: String,
    },
    /// Binding accepted with a soft advisory notice.
    Notice {
        /// Plain-language advisory text.
        message: String,
    },
}

/// Reactive state for the interactive Keyboard Shortcuts modal.
#[derive(Clone)]
pub struct ShortcutsDialogState {
    /// Live shared action registry (same instance passed to `AppBuilder::with_actions`).
    pub actions: ActionRegistry,
    /// Action currently waiting for a keypress in capture mode, if any.
    pub capturing: Signal<Option<ActionId>>,
    /// Inline collision / error / notice feedback banner.
    pub feedback: Signal<Option<CaptureFeedback>>,
    /// Search filter input state for finding shortcuts by name, category, or key.
    pub search: TextFieldState,
    /// Two-step confirmation arm for Reset All to Defaults.
    pub reset_armed: Signal<bool>,
    /// Right-click context menu visibility for a shortcut badge.
    pub ctx_visible: Signal<bool>,
    /// Right-click context menu screen anchor position.
    pub ctx_position: Signal<(f32, f32)>,
    /// Action targeted by the badge right-click context menu.
    pub ctx_target: Signal<Option<ActionId>>,
    /// Whether edits persist to `keybindings.json` / `localStorage` (`false` in isolated tests).
    pub persist_enabled: bool,
}

impl ShortcutsDialogState {
    /// Creates dialog state backed by `actions`.
    #[must_use]
    pub fn new(actions: ActionRegistry, persist_enabled: bool) -> Self {
        Self {
            actions,
            capturing: Signal::new(None),
            feedback: Signal::new(None),
            search: TextFieldState::new(""),
            reset_armed: Signal::new(false),
            ctx_visible: Signal::new(false),
            ctx_position: Signal::new((0.0, 0.0)),
            ctx_target: Signal::new(None),
            persist_enabled,
        }
    }

    /// Opens the modal and resets transient capture/filter/confirmation state.
    pub fn open(&self, open_sig: &Signal<bool>) {
        self.capturing.set(None);
        self.feedback.set(None);
        self.reset_armed.set(false);
        self.search.set("");
        self.ctx_visible.set(false);
        open_sig.set(true);
    }

    /// Closes the modal and clears any active capture, search, or context menu.
    pub fn close(&self, open_sig: &Signal<bool>) {
        self.capturing.set(None);
        self.feedback.set(None);
        self.reset_armed.set(false);
        self.search.set("");
        self.search.focused_signal().set(false);
        self.ctx_visible.set(false);
        open_sig.set(false);
    }

    /// Returns `true` when the modal is visible and waiting for a keypress to record.
    #[must_use]
    pub fn is_capturing(&self, open_sig: &Signal<bool>) -> bool {
        open_sig.get_untracked() && self.capturing.get_untracked().is_some()
    }

    /// Enters live key-capture mode for `action`.
    pub fn start_capture(&self, action: ActionId) {
        self.ctx_visible.set(false);
        self.reset_armed.set(false);
        self.feedback.set(None);
        self.search.focused_signal().set(false);
        self.capturing.set(Some(action));
    }

    /// Cancels active capture or collision prompts without modifying existing bindings.
    pub fn cancel_capture(&self) {
        self.capturing.set(None);
        self.feedback.set(None);
    }

    /// Persists the current registry overrides when persistence is enabled.
    fn persist_if_enabled(&self, toasts: &ToastHost) {
        if !self.persist_enabled {
            return;
        }
        if let Err(err) = keybindings::save_from_registry(&self.actions) {
            let _ = toasts.error(err);
        }
    }

    /// Handles a key press while capture mode is active.
    ///
    /// Returns `true` if the key press was consumed by capture mode.
    pub fn handle_key_capture(
        &self,
        open_sig: &Signal<bool>,
        key: Key,
        mods: Modifiers,
        toasts: &ToastHost,
    ) -> bool {
        if !open_sig.get_untracked() {
            return false;
        }
        let Some(target) = self.capturing.get_untracked() else {
            return false;
        };

        // Bare Escape cancels capture without closing the modal.
        if key == Key::Escape && mods.is_empty() {
            self.cancel_capture();
            return true;
        }

        let proposed = keybindings::shortcut_from_key_event(key, mods);
        let bindings = self.actions.bindings();
        let is_global = bindings
            .iter()
            .find(|b| b.id == target)
            .is_some_and(|b| b.global);

        let conflicts = keybindings::validate_binding(&proposed, target, is_global, &bindings);

        // 1. OS-reserved: reject and stay in capture mode.
        if let Some(BindingConflict::OsReserved { reason }) = conflicts
            .iter()
            .find(|c| matches!(c, BindingConflict::OsReserved { .. }))
        {
            self.feedback.set(Some(CaptureFeedback::Error {
                target,
                message: format!("This shortcut is reserved by your operating system ({reason})."),
            }));
            return true;
        }

        let notice = collect_soft_notice(&conflicts);

        // 2. Direct collision: show inline Swap / Cancel prompt.
        if let Some(BindingConflict::DirectCollision {
            action,
            name,
            is_alternate,
        }) = conflicts
            .iter()
            .find(|c| matches!(c, BindingConflict::DirectCollision { .. }))
        {
            self.feedback.set(Some(CaptureFeedback::Collision {
                target,
                proposed,
                colliding_id: *action,
                colliding_name: name.clone(),
                is_alternate: *is_alternate,
                notice,
            }));
            return true;
        }

        // 3. Clean (or soft advisory only): apply and persist immediately.
        self.actions.set_shortcut(target, Some(proposed));
        self.persist_if_enabled(toasts);
        self.capturing.set(None);
        self.feedback
            .set(notice.map(|message| CaptureFeedback::Notice { message }));
        true
    }

    /// Confirms a pending direct-collision reassignment: unbinds the displaced action
    /// and assigns the proposed chord to the target action.
    pub fn confirm_swap(&self, toasts: &ToastHost) {
        let Some(CaptureFeedback::Collision {
            target,
            proposed,
            colliding_id,
            notice,
            ..
        }) = self.feedback.get_untracked()
        else {
            return;
        };
        self.actions.set_shortcut(colliding_id, None);
        self.actions.set_shortcut(target, Some(proposed));
        self.persist_if_enabled(toasts);
        self.capturing.set(None);
        self.feedback
            .set(notice.map(|message| CaptureFeedback::Notice { message }));
    }

    /// Resets a single action back to its factory default and persists.
    pub fn reset_action(&self, id: ActionId, toasts: &ToastHost) {
        self.ctx_visible.set(false);
        self.capturing.set(None);
        self.feedback.set(None);
        if self.actions.reset(id) {
            self.persist_if_enabled(toasts);
        }
    }

    /// Unbinds a single action (`current_shortcut = None`) and persists.
    pub fn unbind_action(&self, id: ActionId, toasts: &ToastHost) {
        self.ctx_visible.set(false);
        self.capturing.set(None);
        self.feedback.set(None);
        if self.actions.set_shortcut(id, None) {
            self.persist_if_enabled(toasts);
        }
    }

    /// Resets every action back to factory defaults and clears persisted overrides.
    pub fn reset_all(&self, toasts: &ToastHost) {
        self.capturing.set(None);
        self.feedback.set(None);
        self.reset_armed.set(false);
        self.ctx_visible.set(false);
        self.actions.reset_all();
        self.persist_if_enabled(toasts);
    }
}

fn collect_soft_notice(conflicts: &[BindingConflict]) -> Option<String> {
    let mut parts = Vec::new();
    for c in conflicts {
        match c {
            BindingConflict::TextEditingShadow { action } => {
                parts.push(format!(
                    "This global shortcut may interfere with text editing ({action})."
                ));
            }
            BindingConflict::ModifierSubsetHint {
                other_name,
                other_shortcut,
            } => {
                parts.push(format!(
                    "{} ({other_name}) is also bound — watch for modifier overlap.",
                    other_shortcut.display()
                ));
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

/// Read-only 3D viewport pointer & trackpad gestures shown alongside remappable keys.
const POINTER_GESTURES: &[(&str, &str)] = &[
    ("Orbit camera", "Drag"),
    ("Pan camera", "Shift + Drag  or  Right-Drag"),
    ("Zoom camera (cursor-anchored)", "Scroll / Pinch"),
    ("Focus & zoom into atom", "Double-Click"),
    ("Pick atom", "Click"),
    ("Append atom to 3D caliper", "Shift + Click"),
    ("3D part context menu (Isolate/Focus/Edit)", "Right-Click"),
    ("Erase hovered atom in Draw mode", "Alt/Option + Click"),
];

enum DirectoryEntry {
    Action(ActionBinding),
    Gesture {
        action: &'static str,
        binding: &'static str,
    },
}

struct DirectoryCategory {
    name: String,
    entries: Vec<DirectoryEntry>,
}

fn collect_categories(actions: &ActionRegistry) -> Vec<DirectoryCategory> {
    let mut categories: Vec<DirectoryCategory> = Vec::new();
    for binding in actions.bindings() {
        if let Some(cat) = categories.iter_mut().find(|c| c.name == binding.category) {
            cat.entries.push(DirectoryEntry::Action(binding));
        } else {
            let name = binding.category.clone();
            categories.push(DirectoryCategory {
                name,
                entries: vec![DirectoryEntry::Action(binding)],
            });
        }
    }
    categories.push(DirectoryCategory {
        name: "Mouse & Trackpad".to_owned(),
        entries: POINTER_GESTURES
            .iter()
            .map(|&(action, binding)| DirectoryEntry::Gesture { action, binding })
            .collect(),
    });
    categories
}

/// Builds the interactive Keyboard Shortcuts modal when `ui.shortcuts_open` is `true`.
pub fn build_shortcuts_modal(ui: &WorkbenchUi) -> Option<View> {
    if !ui.shortcuts_open.get() {
        return None;
    }

    let can_escape_close =
        ui.shortcuts.capturing.get().is_none() && ui.shortcuts.search.get().trim().is_empty();
    let modal = Modal::new(&ui.shortcuts_open)
        .key("shortcuts-modal")
        // Allow Escape to close the modal only when not capturing a shortcut or filtering.
        .dismiss_on_escape(can_escape_close)
        .dismiss_on_outside(true)
        .on_cancel(clone!([ui], move || {
            ui.shortcuts.close(&ui.shortcuts_open);
        }))
        .content(clone!([ui], move || build_shortcuts_shell(&ui)))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` view for the interactive Keyboard Shortcuts editor.
pub fn build_shortcuts_shell(ui: &WorkbenchUi) -> View {
    // Subscribe to live action bindings, capture state, feedback, search query, and reset arm.
    let _actions_rev = ui.actions.revision().get();
    let capturing = ui.shortcuts.capturing.get();
    let feedback = ui.shortcuts.feedback.get();
    let armed = ui.shortcuts.reset_armed.get();
    let raw_query = ui.shortcuts.search.get();
    let query = raw_query.trim().to_ascii_lowercase();
    let has_overrides = ui.actions.has_overrides();
    let storage_hint = keybindings::storage_location_hint();
    let tc = ThemeContext::current_theme().colors().clone();

    let all_categories = collect_categories(&ui.actions);
    let filtered_categories: Vec<DirectoryCategory> = if query.is_empty() {
        all_categories
    } else {
        all_categories
            .into_iter()
            .filter_map(|cat| {
                let cat_matches = cat.name.to_ascii_lowercase().contains(&query);
                let entries: Vec<DirectoryEntry> = cat
                    .entries
                    .into_iter()
                    .filter(|entry| {
                        cat_matches
                            || match entry {
                                DirectoryEntry::Action(b) => {
                                    b.display_name.to_ascii_lowercase().contains(&query)
                                        || b.current_shortcut.as_ref().is_some_and(|s| {
                                            s.display().to_ascii_lowercase().contains(&query)
                                        })
                                        || (!b.is_customized()
                                            && b.alternate_shortcut.as_ref().is_some_and(|s| {
                                                s.display().to_ascii_lowercase().contains(&query)
                                            }))
                                }
                                DirectoryEntry::Gesture { action, binding } => {
                                    action.to_ascii_lowercase().contains(&query)
                                        || binding.to_ascii_lowercase().contains(&query)
                                }
                            }
                    })
                    .collect();
                if entries.is_empty() {
                    None
                } else {
                    Some(DirectoryCategory {
                        name: cat.name,
                        entries,
                    })
                }
            })
            .collect()
    };

    let body = with_control_size(ControlSize::Small, || {
        let search_input = text_input(&ui.shortcuts.search)
            .key("shortcuts-search-input")
            .placeholder("Filter shortcuts by action, category, or key…")
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0));

        let mut search_row_items = vec![search_input];
        if !query.is_empty() {
            search_row_items.push(
                icon_button(icons::CLOSE, "Clear shortcut filter")
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.search.set("");
                    }))
                    .build()
                    .key("shortcuts-clear-search-btn"),
            );
        }
        let search_bar = hstack(search_row_items)
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width()
            .with_style(|s| s.flex_shrink(0.0));

        let banner_opt = build_banner(ui, capturing, feedback.as_ref());

        let grid: View = if filtered_categories.is_empty() {
            empty_state(format!(
                "No shortcuts match \u{201C}{}\u{201D}",
                raw_query.trim()
            ))
            .description("Try searching by action name, category, or key.")
            .build()
            .fill_width()
            .with_style(|s| s.padding_vh(Space::Xl, Space::Md))
        } else {
            let mut left_cats = Vec::new();
            let mut right_cats = Vec::new();
            for cat in filtered_categories {
                match cat.name.as_str() {
                    keybindings::CAT_VIEWPORT | keybindings::CAT_PHYSICS | "Mouse & Trackpad" => {
                        left_cats.push(cat)
                    }
                    _ => right_cats.push(cat),
                }
            }
            if left_cats.is_empty() && right_cats.len() > 1 {
                let mid = right_cats.len().div_ceil(2);
                left_cats = right_cats.drain(..mid).collect();
            } else if right_cats.is_empty() && left_cats.len() > 1 {
                let mid = left_cats.len().div_ceil(2);
                right_cats = left_cats.drain(mid..).collect();
            }

            let mut cols: Vec<View> = Vec::new();
            if !left_cats.is_empty() {
                cols.push(build_column(ui, &left_cats, capturing, &tc).key("shortcuts-col-left"));
            }
            if !right_cats.is_empty() {
                cols.push(build_column(ui, &right_cats, capturing, &tc).key("shortcuts-col-right"));
            }
            columns(cols)
                .gap(Space::Lg)
                .build()
                .fill_width()
                .with_style(|s| s.padding_right(Space::Md))
                .key("shortcuts-directory-grid")
                .user_data(build_badge_context_menu_registration(ui))
        };

        let scroller = scroll_view(grid)
            .controller(&ui.shortcuts_scroll)
            .key_prefix("shortcuts-scroll")
            .fill()
            .build();

        let storage_caption = label(format!("Custom overrides saved to {storage_hint}"))
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_shrink(0.0));

        let mut parts = vec![search_bar];
        if let Some(banner) = banner_opt {
            parts.push(banner);
        }
        parts.push(scroller);
        parts.push(storage_caption);

        let body_view = vstack(parts)
            .gap(Space::Sm)
            .build()
            .fill_width()
            .with_style(|s| s.flex_grow(1.0).min_height(0.0).overflow(Overflow::Hidden));

        if capturing.is_some() {
            body_view.on_click_event(clone!([ui], move |_| {
                ui.shortcuts.cancel_capture();
                EventResult::Consume
            }))
        } else {
            body_view
        }
    });

    let reset_all_btn: View = with_control_size(ControlSize::Small, || {
        if armed && has_overrides {
            hstack([
                button("Cancel")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.reset_armed.set(false);
                    }))
                    .build()
                    .key("shortcuts-reset-all-cancel"),
                button("Confirm Reset All")
                    .variant(ButtonVariant::Danger)
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.reset_all(&ui.toasts);
                        let _ = ui
                            .toasts
                            .info("Restored all keyboard shortcuts to defaults.");
                    }))
                    .build()
                    .key("shortcuts-reset-all-confirm"),
            ])
            .gap(Space::Xs)
            .build()
        } else {
            Tooltip::new(if has_overrides {
                "Restore all customized shortcuts back to factory defaults"
            } else {
                "All shortcuts are currently using their factory defaults"
            })
            .trigger(
                button("Reset All Defaults")
                    .variant(ButtonVariant::Ghost)
                    .disabled(!has_overrides)
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.reset_armed.set(true);
                    }))
                    .build()
                    .key("shortcuts-reset-all-btn"),
            )
            .build()
        }
    });

    let (dlg_w, dlg_h) = crate::theme::clamped_dialog_size(740.0, 560.0, 900.0, 680.0);
    dialog_shell("Keyboard Shortcuts", body)
        .subtitle(
            "Click any shortcut to remap it. Press Esc to cancel, or right-click a binding to reset or unbind.",
        )
        .body_padding(Space::Md)
        .size(dlg_w, dlg_h)
        .footer_leading(reset_all_btn)
        .confirm_label("Done")
        .on_confirm(clone!([ui], move || {
            ui.shortcuts.close(&ui.shortcuts_open);
        }))
        .build()
        .on_key_down(clone!([ui], move |ev: &KeyEvent| match ev {
            // While a collision prompt is visible, allow Enter/Space to activate Swap/Cancel buttons.
            KeyEvent::Down { key, modifiers, .. }
                if matches!(
                    ui.shortcuts.feedback.get_untracked(),
                    Some(CaptureFeedback::Collision { .. })
                ) && modifiers.is_empty()
                    && matches!(key, Key::Enter | Key::Space) =>
            {
                EventResult::Propagate
            }
            KeyEvent::Down { key, modifiers, .. }
                if ui.shortcuts.handle_key_capture(
                    &ui.shortcuts_open,
                    *key,
                    *modifiers,
                    &ui.toasts,
                ) =>
            {
                EventResult::Consume
            }
            KeyEvent::Down {
                key: Key::Escape,
                modifiers,
                ..
            } if modifiers.is_empty() => {
                if !ui.shortcuts.search.get_untracked().trim().is_empty() {
                    ui.shortcuts.search.set("");
                } else {
                    ui.shortcuts.close(&ui.shortcuts_open);
                }
                EventResult::Consume
            }
            _ => EventResult::Propagate,
        }))
}

fn build_banner(
    ui: &WorkbenchUi,
    capturing: Option<ActionId>,
    feedback: Option<&CaptureFeedback>,
) -> Option<View> {
    if let Some(fb) = feedback {
        let banner = match fb {
            CaptureFeedback::Collision {
                proposed,
                colliding_name,
                is_alternate,
                ..
            } => {
                let swap_btn = button("Swap")
                    .variant(ButtonVariant::Primary)
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.confirm_swap(&ui.toasts);
                    }))
                    .build()
                    .key("shortcuts-collision-swap");
                let cancel_btn = button("Cancel")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([ui], move || {
                        ui.shortcuts.cancel_capture();
                    }))
                    .build()
                    .key("shortcuts-collision-cancel");
                let msg = if *is_alternate {
                    format!(
                        "{} is an alternate shortcut for {colliding_name}. Reassigning will unbind {colliding_name}.",
                        proposed.display()
                    )
                } else {
                    format!(
                        "{} is already assigned to {colliding_name}. Reassign?",
                        proposed.display()
                    )
                };
                alert(msg)
                    .variant(AlertVariant::Warning)
                    .compact()
                    .trailing(hstack([swap_btn, cancel_btn]).gap(Space::Xs).build())
                    .build()
            }
            CaptureFeedback::Error { message, .. } => alert(message)
                .variant(AlertVariant::Error)
                .compact()
                .build(),
            CaptureFeedback::Notice { message } => {
                alert(message).variant(AlertVariant::Info).compact().build()
            }
        };
        return Some(banner.with_style(|s| s.flex_shrink(0.0)).fill_width());
    }

    let target_id = capturing?;
    let binding = ui.actions.binding(target_id)?;
    let mut actions_row: Vec<View> = Vec::new();
    if binding.current_shortcut.is_some() {
        actions_row.push(
            button("Unbind")
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([ui], move || {
                    ui.shortcuts.unbind_action(target_id, &ui.toasts);
                }))
                .build()
                .key("shortcuts-capture-unbind"),
        );
    }
    if binding.is_customized() {
        actions_row.push(
            button("Reset Default")
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([ui], move || {
                    ui.shortcuts.reset_action(target_id, &ui.toasts);
                }))
                .build()
                .key("shortcuts-capture-reset"),
        );
    }
    actions_row.push(
        button("Cancel")
            .variant(ButtonVariant::Ghost)
            .on_click(clone!([ui], move || {
                ui.shortcuts.cancel_capture();
            }))
            .build()
            .key("shortcuts-capture-cancel"),
    );

    let prompt = alert(format!(
        "Recording shortcut for {} — press any key combination, or Esc to cancel.",
        binding.display_name
    ))
    .variant(AlertVariant::Info)
    .compact()
    .trailing(hstack(actions_row).gap(Space::Xs).build())
    .build()
    .with_style(|s| s.flex_shrink(0.0))
    .fill_width();

    Some(prompt)
}

fn build_badge_context_menu_registration(ui: &WorkbenchUi) -> OverlayRegistration {
    OverlayRegistration::ContextMenu(ContextMenuRegistration::new(
        ui.shortcuts.ctx_visible.clone(),
        ui.shortcuts.ctx_position.clone(),
        clone!([ui], Rc::new(move || build_badge_context_menu_content(&ui))),
    ))
}

fn build_badge_context_menu_content(ui: &WorkbenchUi) -> View {
    let Some(target) = ui.shortcuts.ctx_target.get_untracked() else {
        return View::new();
    };
    let Some(binding) = ui.actions.binding(target) else {
        return View::new();
    };
    let mut entries = Vec::new();
    if binding.is_customized() {
        entries.push(
            menu_item("Reset to Default")
                .action(clone!([ui], move || {
                    ui.shortcuts.reset_action(target, &ui.toasts);
                }))
                .into(),
        );
    }
    if binding.current_shortcut.is_some() {
        entries.push(
            menu_item("Unbind")
                .action(clone!([ui], move || {
                    ui.shortcuts.unbind_action(target, &ui.toasts);
                }))
                .into(),
        );
    }
    if entries.is_empty() {
        return View::new();
    }
    menu(entries)
        .close_signal(&ui.shortcuts.ctx_visible)
        .build()
}

fn build_column(
    ui: &WorkbenchUi,
    categories: &[DirectoryCategory],
    capturing: Option<ActionId>,
    tc: &ThemeColors,
) -> View {
    let mut blocks: Vec<View> = Vec::new();
    for (idx, cat) in categories.iter().enumerate() {
        if idx > 0 {
            blocks.push(divider().build());
        }
        blocks.push(build_category(ui, cat, capturing, tc));
    }
    vstack(blocks)
        .gap(Space::Md)
        .build()
        .with_style(|s| s.flex_grow(1.0).flex_basis(0.0).min_width(0.0))
}

fn build_category(
    ui: &WorkbenchUi,
    category: &DirectoryCategory,
    capturing: Option<ActionId>,
    tc: &ThemeColors,
) -> View {
    let mut rows: Vec<View> = Vec::with_capacity(category.entries.len() + 1);
    rows.push(
        label(category.name.to_uppercase())
            .caption()
            .secondary()
            .weight(FontWeight::SemiBold)
            .build(),
    );
    for entry in &category.entries {
        rows.push(build_entry_row(ui, entry, capturing, tc));
    }
    vstack(rows).gap(Space::Xs).build().fill_width()
}

fn build_entry_row(
    ui: &WorkbenchUi,
    entry: &DirectoryEntry,
    capturing: Option<ActionId>,
    tc: &ThemeColors,
) -> View {
    match entry {
        DirectoryEntry::Gesture { action, binding } => {
            let bg = tc.surface;
            let border_col = tc.border.with_alpha(0.5);
            let badge = View::new()
                .with_style(move |s| {
                    s.padding_vh(Space::Px(2.0), Space::Px(8.0))
                        .background(bg)
                        .border(1.0, border_col)
                        .corner_radius(Radius::Sm)
                        .flex_shrink(0.0)
                })
                .child(
                    label(*binding)
                        .caption()
                        .tertiary()
                        .weight(FontWeight::Medium)
                        .build(),
                );
            hstack([
                label(*action)
                    .caption()
                    .secondary()
                    .wrap()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                badge,
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width()
        }
        DirectoryEntry::Action(binding) => {
            let action_id = binding.id;
            let is_capturing = capturing == Some(action_id);
            let is_custom = binding.is_customized();

            let desc = label(&binding.display_name)
                .caption()
                .color(if is_custom {
                    tc.text
                } else {
                    tc.text_secondary
                })
                .weight(if is_custom {
                    FontWeight::Medium
                } else {
                    FontWeight::Normal
                })
                .wrap()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0));

            let badge_text = if is_capturing {
                "Press shortcut…".to_owned()
            } else {
                binding
                    .current_shortcut
                    .as_ref()
                    .map(Shortcut::display)
                    .unwrap_or_else(|| "Unbound".to_owned())
            };

            let (bg, border_col, text_col) = if is_capturing {
                (tc.primary.with_alpha(0.20), tc.primary, tc.primary)
            } else if is_custom {
                (
                    tc.primary.with_alpha(0.12),
                    tc.primary.with_alpha(0.55),
                    tc.text,
                )
            } else if binding.current_shortcut.is_some() {
                (tc.surface_elevated, tc.border, tc.text)
            } else {
                (tc.surface, tc.border.with_alpha(0.5), tc.text_tertiary)
            };

            let current_theme = ThemeContext::current_theme();
            let focus = current_theme.focus_ring();
            let hover_overlay = tc.hover_overlay;
            let focus_ring_color = tc.focus_ring;
            let can_context = is_custom || binding.current_shortcut.is_some();

            let mut badge = View::new()
                .key(format!("shortcut-badge-{}", action_id.0))
                .style(
                    Style::new()
                        .padding_vh(Space::Px(2.0), Space::Px(8.0))
                        .background(bg)
                        .border(1.0, border_col)
                        .corner_radius(Radius::Sm)
                        .flex_shrink(0.0)
                        .cursor(CursorStyle::Pointer),
                )
                .hover_style(if is_capturing {
                    StyleOverride::new().background(bg)
                } else {
                    StyleOverride::new().background_overlay(hover_overlay)
                })
                .focused_style(
                    StyleOverride::new()
                        .outline(focus.width, focus_ring_color)
                        .outline_offset(focus.offset),
                )
                .focusable(true)
                .role(Role::Button)
                .label(format!("Remap {} ({badge_text})", binding.display_name))
                .child(
                    label(&badge_text)
                        .caption()
                        .color(text_col)
                        .weight(FontWeight::Medium)
                        .build(),
                )
                .on_click_event(clone!([ui], move |_| {
                    if is_capturing {
                        ui.shortcuts.cancel_capture();
                    } else {
                        ui.shortcuts.start_capture(action_id);
                    }
                    EventResult::Consume
                }));

            if can_context {
                badge = badge.on_context_menu(clone!([ui], move |e: &PointerEvent| {
                    ui.shortcuts.ctx_target.set(Some(action_id));
                    ui.shortcuts.ctx_position.set((e.x, e.y));
                    ui.shortcuts.ctx_visible.set(true);
                    EventResult::Consume
                }));
            }

            let mut row_items = vec![desc];
            if !is_capturing
                && !is_custom
                && let Some(ref alt) = binding.alternate_shortcut
            {
                let alt_bg = tc.surface;
                let alt_border = tc.border.with_alpha(0.5);
                let alt_badge = Tooltip::new(format!(
                    "Alternate default shortcut for {}",
                    binding.display_name
                ))
                .trigger(
                    View::new()
                        .with_style(move |s| {
                            s.padding_vh(Space::Px(2.0), Space::Px(6.0))
                                .background(alt_bg)
                                .border(1.0, alt_border)
                                .corner_radius(Radius::Sm)
                                .flex_shrink(0.0)
                        })
                        .child(label(alt.display()).caption().tertiary().build()),
                )
                .build()
                .no_shrink();
                row_items.push(alt_badge);
            }
            row_items.push(badge);

            hstack(row_items)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width()
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use lumina::Modifier;

    #[test]
    fn capture_rebind_collision_swap_and_reset_flow() {
        let actions = keybindings::default_registry();
        let state = ShortcutsDialogState::new(actions.clone(), false);
        let open = Signal::new(true);
        let toasts = ToastHost::new();

        // 1. Start capture for Relax (F) and cancel with Escape.
        state.start_capture(keybindings::PHYSICS_RELAX);
        assert!(state.is_capturing(&open));
        assert!(state.handle_key_capture(&open, Key::Escape, Modifiers::none(), &toasts));
        assert!(!state.is_capturing(&open));
        assert!(
            open.get_untracked(),
            "Escape in capture must not close modal"
        );
        assert_eq!(
            actions.shortcut(keybindings::PHYSICS_RELAX),
            Some(Shortcut::key_only(Key::F))
        );

        // 2. Capture a clean chord (Shift+Primary+X) -> applies immediately.
        state.start_capture(keybindings::PHYSICS_RELAX);
        let mac = lumina::platform::mac_keyboard_conventions();
        let primary_shift = Modifiers {
            ctrl: !mac,
            shift: true,
            alt: false,
            meta: mac,
        };
        assert!(state.handle_key_capture(&open, Key::X, primary_shift, &toasts));
        assert!(!state.is_capturing(&open));
        assert_eq!(
            actions.shortcut(keybindings::PHYSICS_RELAX),
            Some(
                Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::X).normalized()
            )
        );

        // 3. Capture a colliding chord (M = Thermal MD) -> prompts for Swap.
        state.start_capture(keybindings::TOOL_MOVE);
        assert!(state.handle_key_capture(&open, Key::M, Modifiers::none(), &toasts));
        assert!(matches!(
            state.feedback.get_untracked(),
            Some(CaptureFeedback::Collision {
                colliding_id,
                ..
            }) if colliding_id == keybindings::PHYSICS_THERMAL_MD
        ));
        state.confirm_swap(&toasts);
        assert_eq!(
            actions.shortcut(keybindings::TOOL_MOVE),
            Some(Shortcut::key_only(Key::M))
        );
        assert_eq!(actions.shortcut(keybindings::PHYSICS_THERMAL_MD), None);

        // 4. Reset All restores factory defaults cleanly.
        state.reset_all(&toasts);
        assert!(!actions.has_overrides());
        assert_eq!(
            actions.shortcut(keybindings::PHYSICS_RELAX),
            Some(Shortcut::key_only(Key::F))
        );
        assert_eq!(
            actions.shortcut(keybindings::PHYSICS_THERMAL_MD),
            Some(Shortcut::key_only(Key::M))
        );
    }
}

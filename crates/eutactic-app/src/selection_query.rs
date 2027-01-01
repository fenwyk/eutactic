//! Composable Atom Selection query bar, Inspector builder card, and `@named` selection sets.
//!
//! Powered by `eutactic_core::selection`, this module exposes a unified query-and-set-algebra
//! workflow across:
//! - The floating `Select (Q)` viewport sub-bar in Full Pro mode (live query input, combine mode,
//!   instant match count, topology expansion, and cluster actions).
//! - The `ATOM SELECTION` Inspector card (shared by Full Pro mode and the Simple Builder `Select`
//!   tab), with plain-language quick-filter chips, live composition summary, and persistent
//!   `@named` selection sets saved in `.eutactic` bundles.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::{NamedSelectionSet, SelectionCombineMode, summarize_selection};
use lumina::{AlignItems, EventResult, Key, Radius, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, badge, button, icon, interactive_surface,
    segmented_control_controlled, text_input,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi, format_count};

/// Curated plain-language quick-filter presets shown as clickable chips in the Selection card.
pub const QUICK_SELECTION_PRESETS: &[(&str, &str, &str)] = &[
    ("Fluorine", "element:F", "Select all fluorine atoms"),
    (
        "Surface H",
        "element:H and passivant",
        "Select terminal hydrogen surface passivants",
    ),
    ("Heavy", "heavy", "Select all non-hydrogen framework atoms"),
    (
        "DRC Issues",
        "drc:any",
        "Select atoms cited by Atomic DRC findings",
    ),
    (
        "High Strain",
        "strain > 0.10",
        "Select atoms with mechanical strain above 100 meV",
    ),
    (
        "Tight Gap",
        "clearance < 0.34nm",
        "Select interface atoms within 0.34 nm of another part",
    ),
    (
        "Active Sites",
        "active",
        "Select bare radical or under-coordinated sites",
    ),
    ("Frozen", "frozen", "Select pinned or frozen atoms"),
];

const COMBINE_LABELS_FULL: &[&str] = &["Replace", "Add", "Subtract", "Intersect"];
const COMBINE_LABELS_SHORT: &[&str] = &["New", "Add", "Sub", "Int"];

/// Evaluates and applies the current query text from `ui.selection_query_input` (or `override_query`)
/// using the active [`SelectionCombineMode`], surfacing a plain-language toast and refreshing the 3D halos.
pub fn apply_selection_query_from_ui(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    override_query: Option<&str>,
) {
    let query = match override_query {
        Some(q) => {
            ui.selection_query_input.set(q);
            q.to_string()
        }
        None => ui.selection_query_input.get_untracked(),
    };
    let trimmed = query.trim();
    if trimmed.is_empty() {
        let _ = ui.toasts.info(
            "Enter a query such as element:F and within 4A of part:rotor, or click a quick filter.",
        );
        return;
    }
    let (mode, res) = {
        let mut st = state.borrow_mut();
        let mode = st.selection_combine_mode;
        let res = st.apply_selection_query(trimmed, mode);
        (mode, res)
    };
    match res {
        Ok((hits, total)) => {
            let msg = match mode {
                SelectionCombineMode::Replace => {
                    format!("Selected {} atom(s).", format_count(total))
                }
                SelectionCombineMode::Add => format!(
                    "Added {} matching atom(s) ({} selected).",
                    format_count(hits),
                    format_count(total)
                ),
                SelectionCombineMode::Subtract => format!(
                    "Subtracted {} matching atom(s) ({} remaining).",
                    format_count(hits),
                    format_count(total)
                ),
                SelectionCombineMode::Intersect => format!(
                    "Intersected with {} matching atom(s) ({} selected).",
                    format_count(hits),
                    format_count(total)
                ),
            };
            let _ = ui.toasts.success(msg);
            ui.bump_scene();
        }
        Err(err) => {
            let _ = ui.toasts.error(err.message);
            ui.bump_hud();
        }
    }
}

/// Saves the active atom selection under the name typed into `ui.selection_set_name_input`.
pub fn save_named_selection_from_ui(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let raw = ui.selection_set_name_input.get_untracked();
    let res = state.borrow_mut().save_named_selection(&raw);
    match res {
        Ok((name, count)) => {
            ui.selection_set_name_input.set("");
            let _ = ui.toasts.success(format!(
                "Saved '@{name}' ({} atoms). Reuse it in any query with @{name}.",
                format_count(count)
            ));
            ui.bump_scene();
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
}

/// Builds the 2-row floating `Select (Q)` viewport sub-bar content for Full Pro mode.
pub fn build_select_subbar_content(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    sel_count: usize,
    has_clipboard: bool,
) -> View {
    let focus_rev = ui.selection_query_focus_rev.get();
    let should_focus = focus_rev > ui.selection_query_last_focus_rev.get();
    if should_focus {
        ui.selection_query_last_focus_rev.set(focus_rev);
    }
    let tc = ThemeContext::current_theme().colors().clone();
    let query_text = ui.selection_query_input.get();
    let (combine_mode, preview) = {
        let mut st = state.borrow_mut();
        let mode = st.selection_combine_mode;
        let trimmed = query_text.trim();
        let prev = if trimmed.is_empty() {
            None
        } else {
            Some(st.preview_selection_query(trimmed))
        };
        (mode, prev)
    };

    let mut input_builder = text_input(&ui.selection_query_input)
        .label("Atom selection query")
        .placeholder("Query: element:F and within 4A of part:rotor");
    if should_focus {
        input_builder = input_builder.request_focus();
    }
    let query_box = input_builder
        .build()
        .key("selection-query-input")
        .on_key_down(clone!([state, ui], move |ev| {
            if ev.key() == Some(Key::Enter) {
                apply_selection_query_from_ui(&state, &ui, None);
                EventResult::Consume
            } else {
                EventResult::Propagate
            }
        }))
        .with_style(|s| s.width(crate::theme::scaled_px(250.0)));

    let combine_seg = Tooltip::new(
        "Combine mode for queries, marquee drag, and saved sets (Replace, Add, Subtract, Intersect)",
    )
    .trigger(
        segmented_control_controlled(
            COMBINE_LABELS_SHORT,
            Some(combine_mode.to_index()),
            clone!([state, ui], move |idx| {
                state.borrow_mut().selection_combine_mode = SelectionCombineMode::from_index(idx);
                ui.bump_hud();
            }),
        )
        .key("selection-combine-segmented")
        .label("Selection combine mode")
        .build()
        .no_shrink(),
    )
    .build();

    let status_badge = match preview {
        Some(Ok(hits)) => badge(format!("{} matched", format_count(hits)))
            .variant(if hits > 0 {
                BadgeVariant::Success
            } else {
                BadgeVariant::Info
            })
            .build()
            .key("marquee-sel-badge")
            .no_shrink(),
        Some(Err(_)) => badge("Check query")
            .variant(BadgeVariant::Warning)
            .build()
            .key("marquee-sel-badge")
            .no_shrink(),
        None => badge(if sel_count == 0 {
            "Drag box or enter query".to_string()
        } else {
            format!("{} selected", format_count(sel_count))
        })
        .variant(if sel_count > 0 {
            BadgeVariant::Success
        } else {
            BadgeVariant::Info
        })
        .build()
        .key("marquee-sel-badge")
        .no_shrink(),
    };

    let row1 = hstack([
        icon(icons::FILTER)
            .size(crate::theme::scaled_px(14.0))
            .color(tc.text_secondary)
            .build()
            .no_shrink(),
        query_box,
        combine_seg,
        button("Apply")
            .variant(ButtonVariant::Primary)
            .on_click(clone!([state, ui], move || {
                apply_selection_query_from_ui(&state, &ui, None);
            }))
            .build()
            .key("selection-query-apply-btn")
            .no_shrink(),
        status_badge,
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build();

    let mut row2: Vec<View> = Vec::new();
    row2.push(
        Tooltip::new("Grow selection by 1 covalent bond hop")
            .trigger(
                button("Grow +1")
                    .variant(ButtonVariant::Ghost)
                    .disabled(sel_count == 0)
                    .on_click(clone!([state, ui], move || {
                        let n = state.borrow_mut().grow_active_selection_bonds(1);
                        let _ = ui.toasts.info(format!(
                            "Expanded selection to {} atom(s).",
                            format_count(n)
                        ));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("selection-grow-btn")
                    .no_shrink(),
            )
            .build(),
    );
    row2.push(
        Tooltip::new("Expand selection to complete covalently connected molecules")
            .trigger(
                button("Molecule")
                    .variant(ButtonVariant::Ghost)
                    .disabled(sel_count == 0)
                    .on_click(clone!([state, ui], move || {
                        let n = state.borrow_mut().expand_active_selection_molecules();
                        let _ = ui.toasts.info(format!(
                            "Selected connected molecule(s) ({} atoms).",
                            format_count(n)
                        ));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("selection-molecule-btn")
                    .no_shrink(),
            )
            .build(),
    );
    row2.push(
        Tooltip::new("Invert atom selection across the entire assembly")
            .trigger(
                button("Invert")
                    .variant(ButtonVariant::Ghost)
                    .on_click(clone!([state, ui], move || {
                        let n = state.borrow_mut().invert_active_selection();
                        let _ = ui
                            .toasts
                            .info(format!("Inverted selection ({} atoms).", format_count(n)));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("selection-invert-btn")
                    .no_shrink(),
            )
            .build(),
    );
    row2.push(
        Tooltip::new("Frame the 3D viewport camera around selected atoms")
            .trigger(
                button("Frame")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FIT_VIEW)
                    .disabled(sel_count == 0)
                    .on_click(clone!([state, ui], move || {
                        if state.borrow_mut().frame_active_selection() {
                            ui.bump_scene();
                        }
                    }))
                    .build()
                    .key("selection-frame-btn")
                    .no_shrink(),
            )
            .build(),
    );

    if sel_count > 0 {
        row2.push(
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
        row2.push(
            button("Duplicate")
                .variant(ButtonVariant::Ghost)
                .on_click(clone!([state, ui], move || {
                    ui.duplicate_selected_cluster(&state);
                }))
                .build()
                .key("marquee-dup-btn")
                .no_shrink(),
        );
        row2.push(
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
        row2.push(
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
        row2.push(
            button("Clear")
                .variant(ButtonVariant::Ghost)
                .icon(icons::CLOSE)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().clear_caliper();
                    ui.bump_scene();
                }))
                .build()
                .key("selection-clear-btn")
                .no_shrink(),
        );
    }
    if has_clipboard {
        row2.push(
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

    vstack([
        row1,
        hstack(row2)
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build(),
    ])
    .gap(Space::Px(3.0))
    .padding(Space::Px(4.0))
    .build()
}

/// Builds the **ATOM SELECTION** Inspector card shared by Full Pro mode and the Simple Builder's
/// `Select` tab (query builder, combine mode, quick-filter chips, topology expansion, and saved `@sets`).
pub fn build_composable_selection_inspector_card(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    compact_simple: bool,
) -> Vec<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let query_text = ui.selection_query_input.get();

    let (sel_count, total_atoms, elem_summary, combine_mode, named_sets, preview) = {
        let mut st = state.borrow_mut();
        let active = st.active_edit_atoms();
        let summary = summarize_selection(&st.assembly, &active, None);
        let elem_str = if summary.element_counts.is_empty() {
            String::new()
        } else {
            summary
                .element_counts
                .iter()
                .take(6)
                .map(|(sym, cnt)| format!("{sym}: {}", format_count(*cnt)))
                .collect::<Vec<_>>()
                .join(" · ")
        };
        let mode = st.selection_combine_mode;
        let sets: Vec<NamedSelectionSet> = st.named_selections.clone();
        let trimmed = query_text.trim();
        let prev = if trimmed.is_empty() {
            None
        } else {
            Some(st.preview_selection_query(trimmed))
        };
        (
            summary.matched_atoms,
            summary.total_atoms,
            elem_str,
            mode,
            sets,
            prev,
        )
    };

    let mut rows: Vec<View> = Vec::new();

    // Header row
    let mut hdr_items: Vec<View> = vec![
        label("ATOM SELECTION")
            .caption()
            .secondary()
            .build()
            .role(Role::Heading { level: 3 })
            .label("Atom Selection"),
        spacer().build(),
        badge(format!(
            "{} / {}",
            format_count(sel_count),
            format_count(total_atoms)
        ))
        .variant(if sel_count > 0 {
            BadgeVariant::Success
        } else {
            BadgeVariant::Info
        })
        .build()
        .key("inspector-selection-count-badge")
        .no_shrink(),
    ];
    if sel_count > 0 {
        hdr_items.push(
            Tooltip::new("Clear current atom selection")
                .trigger(
                    button("")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::CLOSE)
                        .on_click(clone!([state, ui], move || {
                            state.borrow_mut().clear_caliper();
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-selection-clear-btn")
                        .no_shrink(),
                )
                .build(),
        );
    }
    rows.push(
        hstack(hdr_items)
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );

    if !elem_summary.is_empty() {
        rows.push(
            label(elem_summary)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .wrap()
                .build(),
        );
    }

    // Query expression input + Apply
    let query_input = text_input(&ui.selection_query_input)
        .label("Composable atom selection query")
        .placeholder("e.g. element:F and within 4A of part:rotor")
        .build()
        .key(if compact_simple {
            "simple-selection-query-input"
        } else {
            "inspector-selection-query-input"
        })
        .on_key_down(clone!([state, ui], move |ev| {
            if ev.key() == Some(Key::Enter) {
                apply_selection_query_from_ui(&state, &ui, None);
                EventResult::Consume
            } else {
                EventResult::Propagate
            }
        }))
        .with_style(|s| s.flex_grow(1.0).min_width(0.0));

    rows.push(
        hstack([
            query_input,
            button("Apply")
                .variant(ButtonVariant::Primary)
                .on_click(clone!([state, ui], move || {
                    apply_selection_query_from_ui(&state, &ui, None);
                }))
                .build()
                .key(if compact_simple {
                    "simple-selection-apply-btn"
                } else {
                    "inspector-selection-apply-btn"
                })
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    // Live match count or syntax diagnostic
    match preview {
        Some(Ok(hits)) => {
            rows.push(
                label(format!(
                    "Preview: {} matching atom(s) · press Enter or Apply to {}.",
                    format_count(hits),
                    combine_mode.display_name().to_ascii_lowercase()
                ))
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .wrap()
                .build()
                .key("inspector-selection-preview-label"),
            );
        }
        Some(Err(err)) => {
            rows.push(
                label(err.message)
                    .caption()
                    .wrap()
                    .build()
                    .with_style(move |s| s.text_color(tc.warning))
                    .key("inspector-selection-error-label"),
            );
        }
        None => {
            rows.push(
                label(
                    "Combine element, part, within/beyond, bonded to, strain, clearance, charge, drc, or @set.",
                )
                .caption()
                .secondary()
                .wrap()
                .build(),
            );
        }
    }

    // 4-way Combine Mode segmented control
    rows.push(
        segmented_control_controlled(
            COMBINE_LABELS_FULL,
            Some(combine_mode.to_index()),
            clone!([state, ui], move |idx| {
                state.borrow_mut().selection_combine_mode = SelectionCombineMode::from_index(idx);
                ui.bump_hud();
            }),
        )
        .full_width(true)
        .key(if compact_simple {
            "simple-selection-combine-seg"
        } else {
            "inspector-selection-combine-seg"
        })
        .label("Selection combine mode")
        .build()
        .fill_width(),
    );

    // Quick-filter preset chips (2-column grid so labels never clip even at 150% UI scale)
    for (row_idx, chunk) in QUICK_SELECTION_PRESETS.chunks(2).enumerate() {
        let mut chip_row: Vec<View> = Vec::with_capacity(chunk.len());
        for &(title, query_expr, tip) in chunk {
            let q = query_expr.to_string();
            let key_slug = title.to_ascii_lowercase().replace(' ', "-");
            chip_row.push(
                Tooltip::new(format!("{tip} ({query_expr})"))
                    .trigger(
                        button(title)
                            .variant(ButtonVariant::Ghost)
                            .on_click(clone!([state, ui, q], move || {
                                apply_selection_query_from_ui(&state, &ui, Some(&q));
                            }))
                            .build()
                            .key(format!("selection-chip-{key_slug}"))
                            .with_style(|s| s.flex(1.0).min_width(0.0)),
                    )
                    .build()
                    .with_style(|s| s.flex(1.0).min_width(0.0)),
            );
        }
        rows.push(
            hstack(chip_row)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .key(format!("selection-quick-row-{row_idx}"))
                .fill_width(),
        );
    }

    // Composable topology & camera framing actions (2 rows of 2 for 150% UI scale safety)
    rows.push(
        hstack([
            Tooltip::new("Grow selection by 1 covalent bond hop")
                .trigger(
                    button("Grow +1 Bond")
                        .variant(ButtonVariant::Secondary)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            let n = state.borrow_mut().grow_active_selection_bonds(1);
                            let _ = ui.toasts.info(format!(
                                "Expanded selection to {} atom(s).",
                                format_count(n)
                            ));
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-selection-grow-btn")
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            Tooltip::new("Expand selection to complete covalently connected molecules")
                .trigger(
                    button("Whole Molecule")
                        .variant(ButtonVariant::Secondary)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            let n = state.borrow_mut().expand_active_selection_molecules();
                            let _ = ui.toasts.info(format!(
                                "Selected connected molecule(s) ({} atoms).",
                                format_count(n)
                            ));
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-selection-molecule-btn")
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );
    rows.push(
        hstack([
            Tooltip::new("Invert atom selection across the entire assembly")
                .trigger(
                    button("Invert")
                        .variant(ButtonVariant::Ghost)
                        .on_click(clone!([state, ui], move || {
                            let n = state.borrow_mut().invert_active_selection();
                            let _ = ui
                                .toasts
                                .info(format!("Inverted selection ({} atoms).", format_count(n)));
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-selection-invert-btn")
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            Tooltip::new("Frame the 3D viewport camera around selected atoms")
                .trigger(
                    button("Frame")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FIT_VIEW)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            if state.borrow_mut().frame_active_selection() {
                                ui.bump_scene();
                            }
                        }))
                        .build()
                        .key("inspector-selection-frame-btn")
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    // Save Named Selection Set (`@name`) row
    let save_input = text_input(&ui.selection_set_name_input)
        .label("Named selection bookmark")
        .placeholder("Save as @name (e.g. bore_rim)…")
        .build()
        .key(if compact_simple {
            "simple-selection-save-input"
        } else {
            "inspector-selection-save-input"
        })
        .on_key_down(clone!([state, ui], move |ev| {
            if ev.key() == Some(Key::Enter) {
                save_named_selection_from_ui(&state, &ui);
                EventResult::Consume
            } else {
                EventResult::Propagate
            }
        }))
        .with_style(|s| s.flex_grow(1.0).min_width(0.0));

    rows.push(
        hstack([
            save_input,
            Tooltip::new("Bookmark current selection as @name (persisted in .eutactic projects)")
                .trigger(
                    button("Save Set")
                        .variant(ButtonVariant::Secondary)
                        .icon(icons::BOOKMARK)
                        .disabled(sel_count == 0)
                        .on_click(clone!([state, ui], move || {
                            save_named_selection_from_ui(&state, &ui);
                        }))
                        .build()
                        .key(if compact_simple {
                            "simple-selection-save-btn"
                        } else {
                            "inspector-selection-save-btn"
                        })
                        .no_shrink(),
                )
                .build(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    // Saved Named Selection Sets list
    if !named_sets.is_empty() {
        let mut set_rows: Vec<View> = Vec::with_capacity(named_sets.len());
        for set in named_sets {
            let name = set.name.clone();
            let count = set.atom_indices.len();
            let tip_desc = match set.query {
                Some(ref q) => {
                    format!("Apply @{name} ({} atoms · query: {q})", format_count(count))
                }
                None => format!("Apply @{name} ({} atoms)", format_count(count)),
            };
            let bg = tc.surface_elevated;
            let border = tc.border;
            let row_btn = Tooltip::new(tip_desc)
                .trigger(
                    interactive_surface(
                        hstack([
                            icon(icons::BOOKMARK)
                                .size(crate::theme::scaled_px(13.0))
                                .color(tc.primary)
                                .build()
                                .no_shrink(),
                            label(format!("@{name}"))
                                .caption()
                                .monospace()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                            label(format!("{} atoms", format_count(count)))
                                .caption()
                                .secondary()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .no_shrink(),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .padding_edges(Space::Px(4.0), Space::Sm, Space::Px(4.0), Space::Sm)
                        .build()
                        .fill_width(),
                    )
                    .role(Role::Button)
                    .label(format!("Apply saved selection @{name}"))
                    .on_click(clone!([state, ui, name], move || {
                        let mode = state.borrow().selection_combine_mode;
                        match state.borrow_mut().apply_named_selection(&name, mode) {
                            Ok(total) => {
                                let _ = ui.toasts.success(format!(
                                    "{} '@{name}' ({} selected).",
                                    mode.display_name(),
                                    format_count(total)
                                ));
                                ui.bump_scene();
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        }
                    }))
                    .build()
                    .key(format!("saved-selection-apply-{name}"))
                    .with_style(move |s| {
                        s.flex_grow(1.0)
                            .min_width(0.0)
                            .background(bg)
                            .corner_radius(Radius::Sm)
                            .border(1.0, border)
                    }),
                )
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0));

            let insert_btn = Tooltip::new(format!("Insert @{name} into the query bar"))
                .trigger(
                    button("@")
                        .variant(ButtonVariant::Ghost)
                        .on_click(clone!([ui, name], move || {
                            let cur = ui.selection_query_input.get_untracked();
                            let next = if cur.trim().is_empty() {
                                format!("@{name}")
                            } else {
                                format!("{cur} and @{name}")
                            };
                            ui.selection_query_input.set(&next);
                            ui.bump_hud();
                        }))
                        .build()
                        .key(format!("saved-selection-insert-{name}"))
                        .no_shrink(),
                )
                .build();

            let del_btn = Tooltip::new(format!("Delete saved selection @{name}"))
                .trigger(
                    button("")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::TRASH)
                        .on_click(clone!([state, ui, name], move || {
                            if state.borrow_mut().delete_named_selection(&name) {
                                let _ = ui
                                    .toasts
                                    .info(format!("Deleted saved selection '@{name}'."));
                                ui.bump_scene();
                            }
                        }))
                        .build()
                        .key(format!("saved-selection-delete-{name}"))
                        .no_shrink(),
                )
                .build();

            set_rows.push(
                hstack([row_btn, insert_btn, del_btn])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
            );
        }
        rows.push(
            vstack(set_rows)
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .build()
                .key("saved-selections-list")
                .fill_width(),
        );
    }

    vec![
        vstack(rows)
            .gap(Space::Xs)
            .align(AlignItems::Stretch)
            .build()
            .fill_width()
            .key(if compact_simple {
                "simple-composable-selection-card"
            } else {
                "inspector-composable-selection-card"
            }),
    ]
}

#[cfg(test)]
mod tests {
    use eutactic_core::SelectionCombineMode;

    use crate::state::WorkbenchState;

    #[test]
    fn workbench_composable_selection_query_combine_and_named_sets() {
        let mut st = WorkbenchState::new_default();
        let n_atoms = st.assembly.atoms.len();
        assert!(n_atoms > 100);

        // 1. Query fluorine atoms
        let (hits_f, total_f) = st
            .apply_selection_query("element:F", SelectionCombineMode::Replace)
            .expect("element:F query");
        assert!(hits_f > 0);
        assert_eq!(hits_f, total_f);
        assert_eq!(st.batch_selected_atoms.len(), total_f);

        // 2. Save as @fluorines
        let (saved_name, saved_count) = st.save_named_selection("Fluorines").expect("save set");
        assert_eq!(saved_name, "fluorines");
        assert_eq!(saved_count, total_f);

        // 3. Add oxygen atoms via Add combine mode
        let (hits_o, total_fo) = st
            .apply_selection_query("element:O", SelectionCombineMode::Add)
            .expect("element:O add");
        assert!(hits_o > 0);
        assert_eq!(total_fo, total_f + hits_o);

        // 4. Subtract @fluorines via query referencing saved set -> only oxygens remain
        let (_, total_o_only) = st
            .apply_selection_query("selected and not @fluorines", SelectionCombineMode::Replace)
            .expect("subtract @fluorines");
        assert_eq!(total_o_only, hits_o);

        // 5. Grow by 1 covalent bond hop -> strictly grows selection
        let grown = st.grow_active_selection_bonds(1);
        assert!(grown > total_o_only);

        // 6. Invert selection -> exact complement
        let inv = st.invert_active_selection();
        assert_eq!(inv, n_atoms - grown);

        // 7. Project bundle round-trips named selection sets
        let bundle = st.export_project_bundle(crate::state::WorkbenchMode::Design);
        assert_eq!(bundle.edits.named_selections.len(), 1);
        assert_eq!(bundle.edits.named_selections[0].name, "fluorines");
    }
}

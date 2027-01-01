//! Live declarative `.eutactic.toml` recipe editor drawer tab:
//! TOML syntax highlighter, parse-diagnostic squiggle mapper, starter template switcher,
//! and `⌘Enter` live build-and-load into the 3D atomic viewport.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use eutactic_cad::{RecipeFormat, RecipeTemplate};
use lumina::{
    AlignItems, EventResult, KeyEvent, Overflow, Space, SpanStyle, StyledSpan, View, clone,
};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, CodeEditorState, ControlSize, DiagnosticSeverity,
    EditorDiagnostic, ResolvedSyntaxPalette, badge, button, code_editor, fn_highlighter,
    select_with_state, with_control_size,
};

use crate::icons;
use crate::keybindings;
use crate::platform_io;
use crate::state::{WorkbenchState, WorkbenchUi, recipe_fingerprint};

/// Compilation status displayed in the Live Recipe Editor tab header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecipeCompileStatus {
    /// Ready to build (no build triggered from the editor yet).
    Idle,
    /// Last build succeeded and queued into the 3D viewport.
    Success(String),
    /// Last build failed with a parse or validation diagnostic.
    Error(String),
}

const TEMPLATE_LABELS: &[&str] = &[
    RecipeTemplate::SleeveBearing.display_name(),
    RecipeTemplate::HeteroatomicFlexure.display_name(),
    RecipeTemplate::Diamond111Workpiece.display_name(),
];

/// Installs a TOML syntax highlighter on `editor` using the active theme's WCAG-AA
/// [`ResolvedSyntaxPalette`].
pub fn install_toml_highlighter(editor: &CodeEditorState) {
    editor.set_highlighter(fn_highlighter(highlight_toml_line));
}

fn highlight_toml_line(
    _line_idx: usize,
    line: &str,
    palette: &ResolvedSyntaxPalette,
    out: &mut Vec<StyledSpan>,
) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let trimmed_start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(len);
    if trimmed_start == len {
        return;
    }

    // Whole-line comment `# ...`
    if bytes[trimmed_start] == b'#' {
        out.push(StyledSpan::new(
            trimmed_start..len,
            SpanStyle::new().color(palette.comment),
        ));
        return;
    }

    // Section header `[table]` or `[[array_of_tables]]`
    if bytes[trimmed_start] == b'[' {
        let comment_pos = find_unquoted_hash(bytes, trimmed_start);
        let header_end = comment_pos.unwrap_or(len);
        out.push(StyledSpan::new(
            trimmed_start..header_end,
            SpanStyle::new().color(palette.keyword),
        ));
        if let Some(cpos) = comment_pos {
            out.push(StyledSpan::new(
                cpos..len,
                SpanStyle::new().color(palette.comment),
            ));
        }
        return;
    }

    // Detect `key = value` split outside strings.
    let mut i = trimmed_start;
    let mut seen_equals = false;
    while i < len {
        let b = bytes[i];
        if b == b'#' {
            out.push(StyledSpan::new(
                i..len,
                SpanStyle::new().color(palette.comment),
            ));
            break;
        }
        // Quoted string `"..."` or `'...'`
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            i += 1;
            while i < len {
                if quote == b'"' && bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let color = if seen_equals {
                palette.string
            } else {
                palette.function
            };
            out.push(StyledSpan::new(start..i, SpanStyle::new().color(color)));
            continue;
        }
        if b == b'=' && !seen_equals {
            seen_equals = true;
            out.push(StyledSpan::new(
                i..(i + 1),
                SpanStyle::new().color(palette.operator),
            ));
            i += 1;
            continue;
        }
        if matches!(b, b'[' | b']' | b'{' | b'}' | b',' | b'.') {
            out.push(StyledSpan::new(
                i..(i + 1),
                SpanStyle::new().color(palette.operator),
            ));
            i += 1;
            continue;
        }
        // Before `=`: identifier key
        if !seen_equals && (b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.function),
            ));
            continue;
        }
        // After `=`: numeric literal (including negative numbers)
        if seen_equals
            && (b.is_ascii_digit()
                || ((b == b'-' || b == b'+') && i + 1 < len && bytes[i + 1].is_ascii_digit()))
        {
            let start = i;
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'.' | b'_' | b'+' | b'-'))
            {
                i += 1;
            }
            out.push(StyledSpan::new(
                start..i,
                SpanStyle::new().color(palette.number),
            ));
            continue;
        }
        // After `=`: boolean / inline key / identifier
        if seen_equals && (b.is_ascii_alphabetic() || b == b'_') {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let word = &line[start..i];
            if matches!(word, "true" | "false" | "inf" | "nan") {
                out.push(StyledSpan::new(
                    start..i,
                    SpanStyle::new().color(palette.keyword),
                ));
            } else {
                // Inline table key (e.g. `{ value = 10.0 }`)
                let next_non_ws = bytes[i..]
                    .iter()
                    .find(|c| !c.is_ascii_whitespace())
                    .copied();
                if next_non_ws == Some(b'=') {
                    out.push(StyledSpan::new(
                        start..i,
                        SpanStyle::new().color(palette.function),
                    ));
                }
            }
            continue;
        }
        i += 1;
    }
}

fn find_unquoted_hash(bytes: &[u8], start: usize) -> Option<usize> {
    let mut in_quote: Option<u8> = None;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if q == b'"' && b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            in_quote = Some(b);
        } else if b == b'#' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Extracts a 1-based `(line, col)` pair from TOML / JSON parse error strings when present.
#[must_use]
pub fn parse_error_line_col(err: &str) -> Option<(usize, usize)> {
    // Matches `line N, column M` (toml / serde_json) or `line N`
    let lower = err.to_ascii_lowercase();
    let idx = lower.find("line ")?;
    let after = &lower[(idx + 5)..];
    let line_digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    let line = line_digits.parse::<usize>().ok()?;
    let col = after
        .find("column ")
        .and_then(|cidx| {
            let digits: String = after[(cidx + 7)..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.parse::<usize>().ok()
        })
        .unwrap_or(1);
    Some((line.max(1), col.max(1)))
}

/// Converts a 1-based `(line, col)` location into a UTF-8 byte range in `source`
/// suitable for [`EditorDiagnostic`].
#[must_use]
pub fn line_col_to_byte_range(source: &str, line: usize, col: usize) -> Range<usize> {
    let target_line = line.saturating_sub(1);
    let mut offset = 0usize;
    for (idx, seg) in source.split_inclusive('\n').enumerate() {
        if idx == target_line {
            let line_body = seg.trim_end_matches(['\r', '\n']);
            let col_off = col.saturating_sub(1).min(line_body.len());
            let start = offset + col_off;
            let rest = &line_body[col_off..];
            let token_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, ',' | ']' | '}'))
                .unwrap_or(rest.len())
                .max(1)
                .min(rest.len().max(1));
            let end = (start + token_len).min(source.len());
            return start..end.max(start);
        }
        offset += seg.len();
    }
    let end = source.len();
    end.saturating_sub(1)..end
}

fn summarize_error_line(err: &str) -> String {
    let first = err.lines().next().unwrap_or(err).trim();
    if first.chars().count() > 64 {
        let head: String = first.chars().take(61).collect();
        format!("{head}…")
    } else {
        first.to_string()
    }
}

/// Compiles the current `ui.recipe_editor` text, updates inline diagnostics, and loads
/// the resulting assembly into the 3D workbench.
pub fn compile_and_load_recipe_from_editor(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    refit: bool,
) {
    let source = ui.recipe_editor.snapshot().to_string();
    let existing_path = state.borrow().active_recipe_path.clone();
    let res = state
        .borrow_mut()
        .load_recipe_text(&source, existing_path, refit);
    match res {
        Ok(rec) => {
            ui.recipe_editor.set_diagnostics(Vec::new());
            ui.preset_select.selected_signal().set(None);
            ui.sync_recipe_param_inputs(&rec);
            ui.sync_selected_part_inputs(&state.borrow());
            let summary = format!(
                "Built {} · {} part{} · {} mate{}",
                rec.name,
                rec.parts.len(),
                if rec.parts.len() == 1 { "" } else { "s" },
                rec.mates.len(),
                if rec.mates.len() == 1 { "" } else { "s" },
            );
            ui.recipe_editor_status
                .set(RecipeCompileStatus::Success(summary.clone()));
            let _ = ui.toasts.success(format!("Loaded recipe '{}'.", rec.name));
            ui.bump_scene();
        }
        Err(err) => {
            let (line, col) = parse_error_line_col(&err).unwrap_or((1, 1));
            let range = line_col_to_byte_range(&source, line, col);
            ui.recipe_editor.set_diagnostics(vec![EditorDiagnostic::new(
                range,
                DiagnosticSeverity::Error,
                err.clone(),
            )]);
            let short = summarize_error_line(&err);
            ui.recipe_editor_status
                .set(RecipeCompileStatus::Error(short.clone()));
            let _ = ui.toasts.error(format!("Recipe error — {short}"));
        }
    }
}

/// Loads a starter [`RecipeTemplate`] into the embedded editor and builds it immediately.
pub fn load_template_into_recipe_editor(
    template: RecipeTemplate,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let src = template.toml_source();
    ui.recipe_editor.set_text(src);
    ui.recipe_editor.set_diagnostics(Vec::new());
    if let Some(idx) = RecipeTemplate::ALL.iter().position(|&t| t == template) {
        ui.recipe_template_select.selected_signal().set(Some(idx));
    }
    // Starter template starts unsaved so disk path from an earlier file isn't overwritten.
    state.borrow_mut().active_recipe_path = None;
    compile_and_load_recipe_from_editor(state, ui, true);
}

/// Builds the **Recipe Editor** bottom drawer tab body.
///
/// Mounted inside its own `component(...)` in `drc_panel.rs` so frame-rate HUD ticks
/// never disturb text selection or cursor state while typing.
pub fn build_recipe_editor_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let status = ui.recipe_editor_status.get();
    let _actions_rev = ui.actions.revision().get();
    let build_shortcut = ui.actions.shortcut_display(keybindings::RECIPE_BUILD);

    let status_badge = match &status {
        RecipeCompileStatus::Idle => {
            let text = match build_shortcut.as_deref() {
                Some(sc) => format!("Edit TOML · {sc} to build"),
                None => "Edit TOML · click Build & Load".to_owned(),
            };
            badge(text).variant(BadgeVariant::Default).build()
        }
        RecipeCompileStatus::Success(msg) => badge(msg).variant(BadgeVariant::Success).build(),
        RecipeCompileStatus::Error(msg) => Tooltip::new(msg)
            .trigger(badge(msg).variant(BadgeVariant::Error).build())
            .build(),
    };

    let controls = with_control_size(ControlSize::Small, || {
        let template_picker = select_with_state(TEMPLATE_LABELS, &ui.recipe_template_select)
            .label("Starter recipe template")
            .in_toolbar()
            .placeholder("Starter template…")
            .on_change(clone!([state, ui], move |idx, _| {
                if let Some(&tpl) = RecipeTemplate::ALL.get(idx) {
                    load_template_into_recipe_editor(tpl, &state, &ui);
                }
            }))
            .build();

        let mut build_tip = Tooltip::new("Parse recipe and build 3D atomic assembly");
        if let Some(sc) = build_shortcut.clone() {
            build_tip = build_tip.shortcut(sc);
        }
        let build_btn = build_tip
            .trigger(
                button("Build & Load")
                    .variant(ButtonVariant::Primary)
                    .icon(icons::PLAY)
                    .on_click(clone!([state, ui], move || {
                        compile_and_load_recipe_from_editor(&state, &ui, false);
                    }))
                    .build()
                    .key("recipe-editor-build-btn"),
            )
            .build();

        let open_btn = Tooltip::new("Open .eutactic.toml or .eutactic.json from disk")
            .trigger(
                button("Open…")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FOLDER_OPEN)
                    .on_click(clone!([state, ui], move || {
                        ui.open_recipe_via_dialog(&state);
                    }))
                    .build(),
            )
            .build();

        let save_btn =
            Tooltip::new("Save current recipe source (.eutactic.toml)")
                .trigger(
                    button("Save…")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::EXPORT)
                        .on_click(clone!([state, ui], move || {
                            let source = ui.recipe_editor.snapshot().to_string();
                            let default_name = state
                                .borrow()
                                .active_recipe_path
                                .as_ref()
                                .and_then(|p| p.file_name())
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "assembly.eutactic.toml".to_string());
                            let state = Rc::clone(&state);
                            let ui = ui.clone();
                            let source_for_fp = source.clone();
                            platform_io::save_recipe_file(&default_name, source, move |res| {
                                match res {
                                    Ok(Some(saved_path)) => {
                                        let fmt = RecipeFormat::from_path(&saved_path);
                                        let _ = fmt;
                                        {
                                            let mut st = state.borrow_mut();
                                            st.last_recipe_fingerprint =
                                                Some(recipe_fingerprint(&source_for_fp));
                                            st.active_recipe_path = Some(saved_path.clone());
                                            st.recipe_live_watch = true;
                                        }
                                        let _ = ui.toasts.success(format!(
                                            "Saved recipe to {}.",
                                            saved_path.display()
                                        ));
                                        ui.bump_scene();
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        let _ = ui.toasts.error(err);
                                    }
                                }
                            });
                        }))
                        .build(),
                )
                .build();

        hstack([
            label("Template")
                .caption()
                .secondary()
                .build()
                .with_style(|s| s.flex_shrink(0.0)),
            template_picker,
            build_btn,
            open_btn,
            save_btn,
            spacer().build(),
            status_badge.no_shrink(),
        ])
        .align(AlignItems::Center)
        .gap(Space::Sm)
        .build()
        .with_style(|s| s.flex_shrink(0.0))
        .fill_width()
    });

    let editor_view = code_editor(&ui.recipe_editor)
        .key("eutactic-recipe-code-editor")
        .label("Declarative TOML assembly recipe editor")
        .placeholder("# Edit .eutactic.toml recipe and press Build & Load…")
        .line_numbers(true)
        .highlight_active_line(true)
        .tab_width(2)
        .insert_spaces(true)
        .on_key_override(clone!([state, ui], move |ev: &KeyEvent, _ed| {
            if let KeyEvent::Down { key, modifiers, .. } = ev
                && ui.actions.matches_action(
                    keybindings::RECIPE_BUILD,
                    *key,
                    modifiers.ctrl,
                    modifiers.shift,
                    modifiers.alt,
                    modifiers.meta,
                )
            {
                compile_and_load_recipe_from_editor(&state, &ui, false);
                return EventResult::Consume;
            }
            EventResult::Propagate
        }))
        .build()
        .with_style(move |s| {
            s.flex_grow(1.0)
                .min_height(96.0)
                .border(1.0, tc.border)
                .overflow(Overflow::Hidden)
        })
        .fill_width();

    vstack([controls, editor_view])
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("recipe-editor-panel")
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .fill_width()
        .fill_height()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_parse_error_location_extracts_line_and_column() {
        let msg = "TOML parse error at line 14, column 7\nexpected `=`";
        assert_eq!(parse_error_line_col(msg), Some((14, 7)));
        assert_eq!(
            parse_error_line_col("something failed at line 3"),
            Some((3, 1))
        );
        assert_eq!(parse_error_line_col("generic validation error"), None);
    }

    #[test]
    fn byte_range_maps_valid_span_for_multiline_recipe() {
        let src = "name = \"Bearing\"\nouter_radius = 16.0\n";
        let r = line_col_to_byte_range(src, 2, 1);
        assert_eq!(&src[r], "outer_radius");
    }
}

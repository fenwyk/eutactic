//! Preferences modal built with `lumina-ui`'s `dialog_shell`, live theme/accent
//! preview, and cancel-safe snapshots.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_core::{Element, ElementPalette};
use lumina::{AlignItems, Color, Radius, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, color_swatch, dialog_shell, scroll_view,
    segmented_control_controlled, select_with_state, toggle, with_control_size,
};

use crate::preferences::{FrameRateLimit, SizePreset, ThemeChoice, UserPreferences};
use crate::state::{ForceModelKind, WorkbenchState, WorkbenchUi};
use crate::theme::{clamped_dialog_size, format_hex_color, scaled_px};

const FORCE_MODEL_DEFAULT_OPTIONS: &[&str] = &[
    ForceModelKind::UffBaseline.display_name(),
    ForceModelKind::BundledAireboDelta.display_name(),
    ForceModelKind::BundledDftHeteroDelta.display_name(),
];

const REACTIVE_BACKEND_DEFAULT_OPTIONS: &[&str] = &[
    eutactic_phys::ReactiveBackendKind::NeuralMechanosynth.display_name(),
    eutactic_phys::ReactiveBackendKind::LammpsAirebo.display_name(),
    eutactic_phys::ReactiveBackendKind::MlipHttp.display_name(),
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
    let active_tab = ui.prefs_tab.get().min(1);
    let theme_idx = ui.prefs_theme_select.selected_signal().get().unwrap_or(0);
    let custom_path = ui.prefs_custom_theme_path.get();
    let active_choice = ThemeChoice::from_index(theme_idx, &custom_path);
    let is_custom_file = matches!(active_choice, ThemeChoice::CustomFile(_));
    let supports_dark = active_choice.supports_dark_mode();
    let accent_on = ui.prefs_accent_enabled.get();
    let accent_hex = format_hex_color(ui.prefs_accent_swatch.hsv.get().to_color());
    let theme_error = ui.prefs_theme_error.get();
    let tc = ThemeContext::current_theme().colors().clone();
    let _actions_rev = ui.actions.revision().get();
    let scale_hint = match (
        ui.actions
            .shortcut_display(crate::keybindings::VIEW_UI_SCALE_UP),
        ui.actions
            .shortcut_display(crate::keybindings::VIEW_UI_SCALE_DOWN),
    ) {
        (Some(up), Some(down)) => format!(
            "Magnifies toolbars, icon-only controls, inspectors, and dialogs ({up} / {down})."
        ),
        _ => "Magnifies toolbars, icon-only controls, inspectors, and dialogs.".to_owned(),
    };

    let body = with_control_size(ControlSize::Small, || {
        let mut theme_items: Vec<View> = vec![
            section_heading("APPEARANCE & THEME"),
            hstack([
                label("Theme")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                select_with_state(ThemeChoice::SELECTOR_LABELS, &ui.prefs_theme_select)
                    .label("Theme")
                    .on_change(clone!([state, ui], move |_, _| {
                        ui.preview_preferences_draft(&state);
                    }))
                    .build()
                    .with_style(|s| s.width(scaled_px(230.0)))
                    .key("prefs-theme-select"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ];

        if is_custom_file {
            let file_label = if custom_path.trim().is_empty() {
                "No theme file selected".to_owned()
            } else {
                short_display_path(&custom_path)
            };
            theme_items.push(
                hstack([
                    label("Theme file")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    Tooltip::new(if custom_path.trim().is_empty() {
                        "Choose a Lumina TOML or JSON theme file".to_string()
                    } else {
                        custom_path.clone()
                    })
                    .trigger(
                        label(file_label)
                            .caption()
                            .monospace()
                            .secondary()
                            .build()
                            .with_style(|s| s.max_width(148.0)),
                    )
                    .build(),
                    button("Browse…")
                        .variant(ButtonVariant::Secondary)
                        .on_click(clone!([state, ui], move || {
                            ui.browse_custom_theme_file(&state);
                        }))
                        .build()
                        .key("prefs-browse-theme-btn"),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            if let Some(err) = theme_error {
                theme_items.push(
                    label(err)
                        .caption()
                        .color(tc.error)
                        .wrap()
                        .build()
                        .role(lumina::Role::Alert)
                        .live(lumina::Live::Assertive),
                );
            } else {
                theme_items.push(
                    label("Load any Lumina TOML or JSON theme file to restyle the workbench.")
                        .caption()
                        .secondary()
                        .wrap()
                        .build(),
                );
            }
        } else if let Some(err) = theme_error {
            theme_items.push(
                label(err)
                    .caption()
                    .color(tc.error)
                    .wrap()
                    .build()
                    .role(lumina::Role::Alert)
                    .live(lumina::Live::Assertive),
            );
        }

        if supports_dark {
            theme_items.push(
                hstack([
                    label("Dark appearance")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    toggle(&ui.prefs_dark_toggle, "")
                        .a11y_label("Dark appearance")
                        .on_change(clone!([state, ui], move |_| {
                            ui.preview_preferences_draft(&state);
                        }))
                        .build()
                        .key("prefs-dark-toggle"),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        } else {
            theme_items.push(
                label("This theme uses a fixed color polarity.")
                    .caption()
                    .secondary()
                    .build(),
            );
        }

        theme_items.push(
            hstack([
                label("UI size")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                select_with_state(SizePreset::LABELS, &ui.prefs_ui_size_select)
                    .label("UI size")
                    .on_change(clone!([state, ui], move |_, _| {
                        ui.preview_preferences_draft(&state);
                    }))
                    .build()
                    .with_style(|s| s.width(scaled_px(230.0)))
                    .key("prefs-ui-size-select"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        theme_items.push(label(scale_hint).caption().secondary().wrap().build());

        theme_items.push(
            hstack([
                label("Custom accent color")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&ui.prefs_accent_enabled, "")
                    .a11y_label("Custom accent color")
                    .on_change(clone!([state, ui], move |_| {
                        ui.preview_preferences_draft(&state);
                    }))
                    .build()
                    .key("prefs-accent-toggle"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        if accent_on {
            theme_items.push(
                hstack([
                    label("Accent color")
                        .body()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    color_swatch(&ui.prefs_accent_swatch)
                        .show_alpha(false)
                        .label("Accent Color")
                        .key("prefs-accent-swatch")
                        .on_change(clone!([state, ui], move |_c: Color| {
                            ui.preview_preferences_draft(&state);
                        }))
                        .build(),
                    label(accent_hex)
                        .caption()
                        .monospace()
                        .tabular_nums()
                        .secondary()
                        .build(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        }

        theme_items.push(
            hstack([
                label("Starter theme template")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                button("Export Current Theme…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([ui], move || {
                        ui.export_current_theme();
                    }))
                    .build()
                    .key("prefs-export-theme-btn"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        let unit_sel = ui.prefs_unit_select.selected_signal().get().unwrap_or(0);
        theme_items.push(
            hstack([
                label("Display units")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                segmented_control_controlled(
                    &["nm", "Å"],
                    Some(unit_sel),
                    clone!([ui], move |idx| {
                        ui.prefs_unit_select.selected_signal().set(Some(idx));
                    }),
                )
                .key("prefs-unit-select")
                .label("Display units")
                .build()
                .no_shrink(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );

        let appearance_rows = vstack(theme_items).gap(Space::Sm).build().fill_width();

        let style_sel = ui.prefs_style_select.selected_signal().get().unwrap_or(0);
        let palette_sel = ElementPalette::from_index(
            ui.prefs_element_palette_select
                .selected_signal()
                .get()
                .unwrap_or(0),
        );
        let gizmo_sel = ui.prefs_gizmo_select.selected_signal().get().unwrap_or(1);
        let preview_elements = [
            Element::C,
            Element::H,
            Element::O,
            Element::N,
            Element::F,
            Element::Si,
            Element::S,
            Element::Cl,
        ];
        let palette_swatches: Vec<View> = preview_elements
            .into_iter()
            .map(|el| {
                let [r, g, b] = el.palette_rgb(palette_sel);
                let dot = View::new().with_style(move |s| {
                    s.width(scaled_px(12.0))
                        .height(scaled_px(12.0))
                        .background(Color::srgba(r, g, b, 1.0))
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Full)
                        .flex_shrink(0.0)
                });
                Tooltip::new(format!("{} ({})", el.display_name(), el.symbol()))
                    .trigger(
                        hstack([dot, label(el.symbol()).caption().secondary().build()])
                            .gap(Space::Xs)
                            .align(AlignItems::Center)
                            .build(),
                    )
                    .build()
            })
            .collect();
        let viewport_rows = vstack([
            section_heading("VIEWPORT & GIZMOS"),
            hstack([
                label("Default render style")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                segmented_control_controlled(
                    &["Space-Filling", "Ball & Stick", "Lattice"],
                    Some(style_sel),
                    clone!([ui], move |idx| {
                        ui.prefs_style_select.selected_signal().set(Some(idx));
                    }),
                )
                .key("prefs-style-select")
                .label("Default render style")
                .build()
                .no_shrink(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            hstack([
                label("Element color palette")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                select_with_state(ElementPalette::LABELS, &ui.prefs_element_palette_select)
                    .label("Element color palette")
                    .on_change(clone!([state, ui], move |_, _| {
                        ui.preview_preferences_draft(&state);
                    }))
                    .build()
                    .with_style(|s| s.width(scaled_px(230.0)))
                    .key("prefs-element-palette-select"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            hstack(palette_swatches)
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .fill_width()
                .key("prefs-element-palette-preview"),
            hstack([
                label("Mate axis gizmo")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                segmented_control_controlled(
                    &["Off", "Auto", "Always"],
                    Some(gizmo_sel),
                    clone!([ui], move |idx| {
                        ui.prefs_gizmo_select.selected_signal().set(Some(idx));
                    }),
                )
                .key("prefs-gizmo-select")
                .label("Mate axis gizmo")
                .build()
                .no_shrink(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            select_row(
                "Frame rate limit",
                FrameRateLimit::LABELS,
                &ui.prefs_fps_limit_select,
                "prefs-fps-limit-select",
            ),
            label("Caps active rendering (240 fps default) and idles GPU when stationary. VSync locks frame pacing to your display refresh rate.")
                .caption()
                .secondary()
                .wrap()
                .build(),
            toggle_row(
                "Show cutaway plane frame while slicing",
                &ui.prefs_cut_frame_toggle,
                None,
            ),
            toggle_row(
                "Hide surface hydrogens by default",
                &ui.prefs_hide_h_toggle,
                None,
            ),
            toggle_row(
                "Slice housing parts only by default",
                &ui.prefs_cut_housing_toggle,
                None,
            ),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let force_is_neural = ui.prefs_force_select.selected_signal().get().unwrap_or(0)
            != ForceModelKind::UffBaseline.index();
        let fire_is_neural = ui.prefs_fire_warmstart_toggle.get();
        let polar_is_neural = ui
            .prefs_polar_charge_select
            .selected_signal()
            .get()
            .unwrap_or(0)
            == eutactic_phys::PartialChargeMode::Neural.index();
        let yield_is_neural = ui
            .prefs_yield_mode_select
            .selected_signal()
            .get()
            .unwrap_or(0)
            == eutactic_core::ChemicalYieldMode::Neural.index();
        let reactive_is_neural = ui
            .prefs_reactive_select
            .selected_signal()
            .get()
            .unwrap_or(0)
            == eutactic_phys::ReactiveBackendKind::NeuralMechanosynth.live_index();
        let cavity_ao_is_neural = ui
            .prefs_cavity_ao_select
            .selected_signal()
            .get()
            .unwrap_or(0)
            == crate::cavity_ao::CavityAoMode::Neural.index();
        let denoise_is_neural = ui.prefs_denoise_toggle.get();
        let surrogate_is_on = ui.prefs_design_surrogate_toggle.get();
        let active_neural_count = usize::from(force_is_neural)
            + usize::from(fire_is_neural)
            + usize::from(polar_is_neural)
            + usize::from(yield_is_neural)
            + usize::from(reactive_is_neural)
            + usize::from(cavity_ao_is_neural)
            + usize::from(denoise_is_neural)
            + usize::from(surrogate_is_on);

        let neural_summary_btn = if active_neural_count > 0 {
            button("Turn All Off")
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([ui], move || {
                    ui.disable_all_neural_preferences_draft();
                }))
                .build()
                .key("prefs-neural-disable-all-btn")
        } else {
            button("Enable Recommended")
                .variant(ButtonVariant::Secondary)
                .on_click(clone!([ui], move || {
                    ui.restore_neural_preferences_draft();
                }))
                .build()
                .key("prefs-neural-enable-all-btn")
        };

        let neural_summary_rows = vstack([
            hstack([
                label(format!("{active_neural_count} of 8 local neural & surrogate models enabled"))
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                neural_summary_btn.no_shrink(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            label("All neural models are compact, run 100% locally offline (MIT / Apache-2.0), and can be disabled individually or turned off completely.")
                .caption()
                .secondary()
                .wrap()
                .build(),
        ])
        .gap(Space::Xs)
        .build()
        .fill_width();

        let neural_physics_rows = vstack([
            section_heading("PHYSICS & CHEMISTRY SOLVERS"),
            select_row(
                "Default force model",
                FORCE_MODEL_DEFAULT_OPTIONS,
                &ui.prefs_force_select,
                "prefs-force-select",
            ),
            label("Two-Scale Δ-NN packs add a conservative quantum residual on top of analytical UFF. Choose UFF Baseline to disable force-field neural weights completely.")
                .caption()
                .secondary()
                .wrap()
                .build(),
            toggle_row(
                "Neural FIRE warm-start & preconditioner",
                &ui.prefs_fire_warmstart_toggle,
                Some("prefs-fire-warmstart-toggle"),
            ),
            label("Preconditions FIRE relaxation and live sculpting with a 13.5 KB equivariant stiffness network (~2–10× fewer steps). Exact conservative forces still gate every step and convergence; turn off to run plain standard FIRE.")
                .caption()
                .secondary()
                .wrap()
                .build(),
            select_row(
                "Polar surface charges",
                eutactic_phys::PartialChargeMode::LABELS,
                &ui.prefs_polar_charge_select,
                "prefs-polar-charge-select",
            ),
            label(eutactic_phys::POLAR_CHARGES_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
            select_row(
                "Chemical yield & risk (DFM/CAM)",
                eutactic_core::ChemicalYieldMode::LABELS,
                &ui.prefs_yield_mode_select,
                "prefs-yield-mode-select",
            ),
            label(eutactic_core::YIELD_PREDICTOR_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
            select_row(
                "Default reactive backend",
                REACTIVE_BACKEND_DEFAULT_OPTIONS,
                &ui.prefs_reactive_select,
                "prefs-reactive-select",
            ),
            label(eutactic_phys::REACTIVE_NN_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let neural_rendering_rows = vstack([
            section_heading("VIEWPORT & RENDERING"),
            select_row(
                "Cavity shading (AO)",
                crate::cavity_ao::CavityAoMode::LABELS,
                &ui.prefs_cavity_ao_select,
                "prefs-cavity-ao-select",
            ),
            label(crate::cavity_ao::CAVITY_AO_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
            toggle_row(
                "Neural WGSL path-trace denoiser (opt-out for raw Monte Carlo)",
                &ui.prefs_denoise_toggle,
                Some("prefs-denoise-toggle"),
            ),
            label(crate::pathtracer_denoiser::DENOISER_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let neural_design_rows = vstack([
            section_heading("DESIGN OPTIMIZATION"),
            toggle_row(
                "On-the-fly Design-Sweep GP surrogate & Bayesian optimizer",
                &ui.prefs_design_surrogate_toggle,
                Some("prefs-design-surrogate-toggle"),
            ),
            label(eutactic_cad::DESIGN_SWEEP_SURROGATE_UI_EXPLANATION)
                .caption()
                .secondary()
                .wrap()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let profile_sel = ui.prefs_profile_select.selected_signal().get().unwrap_or(0);
        let workspace_rows = vstack([
            section_heading("WORKSPACE MODE"),
            hstack([
                label("Authoring experience")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                segmented_control_controlled(
                    &["Pro Mode", "Simple Mode"],
                    Some(profile_sel),
                    clone!([ui], move |idx| {
                        ui.prefs_profile_select.selected_signal().set(Some(idx));
                    }),
                )
                .full_width(true)
                .key("prefs-profile-select")
                .label("Authoring experience")
                .build()
                .with_style(|s| s.width(scaled_px(220.0)).flex_shrink(0.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            label("Simple (Beginner) Mode spotlights Freehand Draw, 3D Box Fill, Sculpt, and 1-click Relax/MD while hiding advanced engineering panels. Switching modes never loses edits.")
                .caption()
                .secondary()
                .wrap()
                .build(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let shortcuts_rows = vstack([
            section_heading("KEYBOARD SHORTCUTS"),
            hstack([
                label("Remap viewport, editing, file, and physics shortcuts")
                    .body()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                button("Customize Shortcuts…")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        ui.toggle_shortcuts_dialog(&state);
                    }))
                    .build()
                    .key("prefs-customize-shortcuts-btn"),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ])
        .gap(Space::Sm)
        .build()
        .fill_width();

        let tab_switcher = segmented_control_controlled(
            &["General", "Neural Models"],
            Some(active_tab),
            clone!([ui], move |idx| {
                ui.prefs_tab.set(idx);
            }),
        )
        .full_width(true)
        .key("prefs-tab-switcher")
        .label("Preferences category")
        .build()
        .fill_width()
        .no_shrink();

        let storage_caption = label(format!("Saved to {storage_hint}"))
            .caption()
            .secondary()
            .build();

        let tab_scroll = if active_tab == 0 {
            let content = vstack([
                workspace_rows,
                divider().build(),
                appearance_rows,
                divider().build(),
                viewport_rows,
                divider().build(),
                shortcuts_rows,
                storage_caption,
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
        } else {
            let content = vstack([
                neural_summary_rows,
                divider().build(),
                neural_physics_rows,
                divider().build(),
                neural_rendering_rows,
                divider().build(),
                neural_design_rows,
                storage_caption,
            ])
            .gap(Space::Md)
            .build()
            .fill_width()
            .with_style(|s| s.padding_right(Space::Md));

            scroll_view(content)
                .controller(&ui.prefs_neural_scroll)
                .key_prefix("prefs-neural-scroll")
                .fill()
                .build()
        };

        vstack([tab_switcher, tab_scroll])
            .gap(Space::Md)
            .build()
            .fill_width()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_height(0.0)
                    .overflow(lumina::Overflow::Hidden)
            })
    });

    let reset_btn = button("Reset Defaults")
        .variant(ButtonVariant::Ghost)
        .on_click(clone!([state, ui], move || {
            ui.reset_preferences_draft(&state);
        }))
        .build()
        .key("prefs-reset-btn");

    let (dlg_w, dlg_h) = clamped_dialog_size(560.0, 568.0, 760.0, 680.0);
    dialog_shell("Preferences", body)
        .subtitle("Configure workspace, theme, viewport defaults, and local neural models.")
        .body_padding(Space::Md)
        .size(dlg_w, dlg_h)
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

fn short_display_path(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| path.to_owned(), str::to_owned)
}

fn section_heading(text: &str) -> View {
    label(text)
        .caption()
        .secondary()
        .build()
        .role(lumina::Role::Heading { level: 3 })
        .label(text)
}

fn toggle_row(caption: &str, sig: &lumina::Signal<bool>, key: Option<&'static str>) -> View {
    let mut t = toggle(sig, "").a11y_label(caption).build();
    if let Some(k) = key {
        t = t.key(k);
    }
    hstack([
        label(caption)
            .body()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        t,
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
            .label(caption)
            .build()
            .with_style(|s| s.width(scaled_px(230.0)))
            .key(key),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

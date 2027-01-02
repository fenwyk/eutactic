//! Declarative assembly recipe Inspector controls: live file-watch toggle, Reload/Save actions,
//! inline parse error banner, and dynamic `NumberInput` rows generated from `[params.*]`.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{AssemblyRecipe, RecipeFormat};
use lumina::{AlignItems, Radius, Role, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    AlertVariant, BadgeVariant, ButtonVariant, NumberInputState, alert, badge, button,
    number_input, toggle,
};

use crate::icons;
use crate::platform_io;
use crate::state::{WorkbenchState, WorkbenchUi, recipe_fingerprint};

/// Builds the Inspector sections for an active declarative [`AssemblyRecipe`].
pub fn build_recipe_inspector_sections(
    recipe: &AssemblyRecipe,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    let (path_opt, watch_on, recipe_err, unit) = {
        let st = state.borrow();
        (
            st.active_recipe_path.clone(),
            st.recipe_live_watch,
            st.recipe_error.clone(),
            st.length_unit,
        )
    };
    ui.recipe_watch_toggle.set(watch_on);
    ui.sync_recipe_param_inputs(recipe);

    sections.push(
        label("DECLARATIVE RECIPE")
            .caption()
            .secondary()
            .build()
            .role(Role::Heading { level: 3 })
            .label("Declarative Recipe"),
    );

    if let Some(err_msg) = recipe_err {
        sections.push(
            alert(err_msg)
                .variant(AlertVariant::Error)
                .build()
                .key("recipe-error-banner")
                .fill_width(),
        );
    }

    let file_label = path_opt
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Unsaved Recipe".to_string());

    sections.push(
        vstack([
            label(&recipe.name).body().build(),
            label(file_label).caption().secondary().monospace().build(),
        ])
        .gap(Space::Px(2.0))
        .build()
        .key("recipe-header-card"),
    );

    if !recipe.description.trim().is_empty() {
        sections.push(label(&recipe.description).caption().secondary().build());
    }

    if path_opt.is_some() {
        sections.push(
            hstack([
                toggle(&ui.recipe_watch_toggle, "Live file watch")
                    .on_change(clone!([state, ui], move |enabled| {
                        state.borrow_mut().recipe_live_watch = enabled;
                        ui.bump_scene();
                    }))
                    .build(),
                spacer().build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }

    let reload_btn = Tooltip::new(if path_opt.is_some() {
        "Reload recipe source from disk"
    } else {
        "Save this recipe to disk first to enable Reload"
    })
    .trigger(
        button("Reload")
            .variant(ButtonVariant::Ghost)
            .icon(icons::RESET)
            .disabled(path_opt.is_none())
            .on_click(clone!([state, ui], move || {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let p_opt = state.borrow().active_recipe_path.clone();
                    if let Some(path) = p_opt {
                        let res = state.borrow_mut().load_recipe_from_path(path, false);
                        match res {
                            Ok(rec) => {
                                ui.sync_recipe_param_inputs(&rec);
                                if let Ok(toml) = rec.to_toml_string() {
                                    ui.sync_recipe_editor_text(&toml);
                                }
                                let _ = ui.toasts.success(format!("Reloaded '{}'.", rec.name));
                            }
                            Err(err) => {
                                state.borrow_mut().recipe_error = Some(err.clone());
                                let _ = ui.toasts.error(err);
                            }
                        }
                        ui.bump_scene();
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (&state, &ui);
                }
            }))
            .build()
            .with_style(|s| s.flex_grow(1.0)),
    )
    .build()
    .with_style(|s| s.flex_grow(1.0));

    let save_btn = button("Save Recipe…")
        .variant(ButtonVariant::Ghost)
        .icon(icons::EXPORT)
        .on_click(clone!([state, ui], move || {
            let (rec_opt, path_opt) = {
                let st = state.borrow();
                (st.active_recipe.clone(), st.active_recipe_path.clone())
            };
            let Some(rec) = rec_opt else {
                return;
            };
            let default_name = path_opt
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "assembly.eutactic.toml".to_string());
            let fmt = path_opt
                .as_deref()
                .map_or(RecipeFormat::Toml, RecipeFormat::from_path);
            let serialized = match fmt {
                RecipeFormat::Json => rec.to_json_string(),
                RecipeFormat::Toml => rec.to_toml_string(),
            };
            match serialized {
                Ok(text) => {
                    let state = Rc::clone(&state);
                    let ui = ui.clone();
                    let text_for_fp = text.clone();
                    platform_io::save_recipe_file(&default_name, text, move |res| match res {
                        Ok(Some(saved_path)) => {
                            {
                                let mut st = state.borrow_mut();
                                st.last_recipe_fingerprint = Some(recipe_fingerprint(&text_for_fp));
                                st.active_recipe_path = Some(saved_path.clone());
                                st.recipe_live_watch = true;
                            }
                            let _ = ui
                                .toasts
                                .success(format!("Saved recipe to {}.", saved_path.display()));
                            ui.bump_scene();
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let _ = ui.toasts.error(err);
                        }
                    });
                }
                Err(err) => {
                    let _ = ui.toasts.error(err.to_string());
                }
            }
        }))
        .build()
        .with_style(|s| s.flex_grow(1.0));

    let edit_src_btn = button("Edit Source")
        .variant(ButtonVariant::Ghost)
        .icon(icons::FILE_CODE)
        .on_click(clone!([state, ui], move || {
            ui.open_recipe_editor(&state);
        }))
        .build()
        .with_style(|s| s.flex_grow(1.0));

    let hero_cam_btn = Tooltip::new(
        "Save current 3D viewport angle as this recipe's default hero view on open & Reset (R)",
    )
    .trigger(
        button("Hero View")
            .variant(ButtonVariant::Ghost)
            .icon(icons::FIT_VIEW)
            .on_click(clone!([state, ui], move || {
                let res = state.borrow_mut().capture_hero_camera_to_recipe();
                match res {
                    Ok((msg, toml)) => {
                        ui.sync_recipe_editor_text(&toml);
                        let _ = ui.toasts.success(msg);
                    }
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
                ui.bump_scene();
            }))
            .build()
            .key("recipe-set-hero-camera-btn")
            .with_style(|s| s.flex_grow(1.0)),
    )
    .build()
    .with_style(|s| s.flex_grow(1.0));

    sections.push(
        hstack([edit_src_btn, save_btn])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );
    sections.push(
        hstack([reload_btn, hero_cam_btn])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );

    sections.push(divider().build());
    let sweep_btn = Tooltip::new(
        "Open Design Sweep & Bayesian Optimizer in the bottom drawer to sweep these recipe parameters",
    )
    .trigger(
        button("Design Sweep")
            .variant(ButtonVariant::Ghost)
            .icon(icons::GAUGE)
            .on_click(clone!([state, ui], move || {
                ui.open_design_sweep(&state);
            }))
            .build()
            .key("inspector-recipe-design-sweep-btn")
            .no_shrink(),
    )
    .build();
    sections.push(
        hstack([
            label("PARAMETERS")
                .caption()
                .secondary()
                .build()
                .role(Role::Heading { level: 3 })
                .label("Recipe Parameters"),
            spacer().build(),
            sweep_btn,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );

    if recipe.params.is_empty() {
        sections.push(
            label("No tunable parameters declared in this recipe.")
                .caption()
                .secondary()
                .build(),
        );
    } else {
        let param_states: Vec<(String, String, bool, f32, f32, f32, NumberInputState)> = {
            let map = ui.recipe_param_inputs.borrow();
            recipe
                .params
                .iter()
                .filter_map(|(key, param)| {
                    let st = map.get(key)?.clone();
                    let is_length_a = param.unit.as_deref() == Some("Å");
                    let raw_lo = param.min.unwrap_or(-1_000.0);
                    let raw_hi = param.max.unwrap_or(1_000.0);
                    let raw_step = param.step.unwrap_or(0.5).max(0.01);
                    let (lo, hi, step) = if is_length_a {
                        (
                            unit.from_angstrom_f32(raw_lo),
                            unit.from_angstrom_f32(raw_hi),
                            unit.from_angstrom_f32(raw_step).max(0.01),
                        )
                    } else {
                        (raw_lo as f32, raw_hi as f32, raw_step as f32)
                    };
                    let base_lbl = param.display_label(key);
                    let display_lbl = if is_length_a {
                        format!("{base_lbl} ({})", unit.suffix())
                    } else if let Some(ref u) = param.unit
                        && !u.trim().is_empty()
                    {
                        format!("{base_lbl} ({u})")
                    } else {
                        base_lbl
                    };
                    Some((key.clone(), display_lbl, is_length_a, lo, hi, step, st))
                })
                .collect()
        };

        for (key, lbl, is_length_a, lo, hi, step, num_state) in param_states {
            let key_for_cb = key.clone();
            let input = number_input(&num_state)
                .key(format!("recipe-num-{key}"))
                .label(lbl.as_str())
                .range(lo, hi)
                .step(step)
                .on_change(clone!([state, ui, key_for_cb], move |v| {
                    let canonical = if is_length_a {
                        ui.length_unit.get_untracked().to_angstrom_f64(v)
                    } else {
                        f64::from(v)
                    };
                    let toml_sync = {
                        let mut st = state.borrow_mut();
                        let should_update = st
                            .active_recipe
                            .as_ref()
                            .and_then(|r| r.params.get(&key_for_cb))
                            .is_some_and(|slot| (slot.value - canonical).abs() > 1e-6);
                        if should_update {
                            st.push_undo_snapshot();
                            let toml = if let Some(ref mut rec) = st.active_recipe
                                && let Some(slot) = rec.params.get_mut(&key_for_cb)
                            {
                                slot.value = canonical;
                                rec.to_toml_string().ok()
                            } else {
                                None
                            };
                            st.request_rebuild_preserving_undo(false);
                            toml
                        } else {
                            None
                        }
                    };
                    if let Some(toml) = toml_sync {
                        ui.sync_recipe_editor_text(&toml);
                    }
                    ui.bump_scene();
                }))
                .build()
                .with_style(|s| s.width(84.0).flex_shrink(0.0));

            sections.push(
                hstack([
                    label(lbl)
                        .caption()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    input,
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .build()
                .key(format!("recipe-param-{key}"))
                .fill_width(),
            );
        }
    }

    // Instant (< 0.1 ms) live GP surrogate preview when a fitted surrogate matches this recipe.
    let live_surrogate = {
        let st = state.borrow();
        if st.use_design_sweep_surrogate {
            st.design_sweep
                .as_ref()
                .and_then(|rep| rep.surrogate.as_ref())
                .and_then(|sur| sur.predict_recipe(recipe).map(|pred| (sur.clone(), pred)))
        } else {
            None
        }
    };
    if let Some((sur, pred)) = live_surrogate {
        let tc = ThemeContext::current_theme().colors().clone();
        let pct = (pred.p_drc_clean * 100.0).round() as u32;
        let drc_variant = if pred.p_drc_clean >= 0.80 {
            BadgeVariant::Success
        } else if pred.p_drc_clean >= 0.45 {
            BadgeVariant::Warning
        } else {
            BadgeVariant::Error
        };
        let mut preview_rows: Vec<View> = vec![
            hstack([
                label("LIVE GP PREVIEW")
                    .caption()
                    .tertiary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                badge(format!("{pct}% DRC-Clean"))
                    .variant(drc_variant)
                    .build()
                    .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ];

        if let Some(gap) = pred.min_clearance_a {
            preview_rows.push(surrogate_kv_row(
                "Est. min gap",
                format!(
                    "{} ± {}",
                    unit.format_angstrom(gap.mean),
                    unit.format_angstrom(gap.std_dev)
                ),
            ));
        }
        if let Some(pmf) = pred.pmf_barrier_mev {
            preview_rows.push(surrogate_kv_row(
                "Est. PMF barrier",
                format!("{:.1} ± {:.1} meV", pmf.mean, pmf.std_dev),
            ));
        }
        preview_rows.push(surrogate_kv_row(
            "Est. peak strain",
            format!(
                "{:.2} ± {:.2} eV",
                pred.peak_strain_ev.mean, pred.peak_strain_ev.std_dev
            ),
        ));
        if let Some(jit) = pred.thermal_jitter_pm {
            preview_rows.push(surrogate_kv_row(
                "Est. 300 K jitter",
                format!("{:.1} ± {:.1} pm", jit.mean, jit.std_dev),
            ));
        }
        preview_rows.push(
            label(format!(
                "Instant estimate from {} exact sweep points (exact DRC & forces still verify every edit).",
                sur.n_observations
            ))
            .caption()
            .tertiary()
            .wrap()
            .build(),
        );

        let bg = tc.surface_elevated;
        let border = tc.border;
        sections.push(
            vstack(preview_rows)
                .gap(Space::Px(3.0))
                .align(AlignItems::Stretch)
                .padding(Space::Sm)
                .build()
                .key("recipe-surrogate-preview-card")
                .with_style(move |s| {
                    s.background(bg)
                        .border(1.0, border)
                        .corner_radius(Radius::Sm)
                })
                .fill_width(),
        );
    }

    sections
}

fn surrogate_kv_row(key: &str, value: String) -> View {
    hstack([
        label(key)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        label(value)
            .caption()
            .monospace()
            .tabular_nums()
            .build()
            .no_shrink(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

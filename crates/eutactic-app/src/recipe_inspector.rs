//! Declarative assembly recipe Inspector controls: live file-watch toggle, Reload/Save actions,
//! inline parse error banner, and dynamic `NumberInput` rows generated from `[params.*]`.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{AssemblyRecipe, RecipeFormat, RecipeTemplate};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{
    AlertVariant, ButtonVariant, NumberInputState, alert, button, number_input, toggle,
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
    let (path_opt, watch_on, recipe_err) = {
        let st = state.borrow();
        (
            st.active_recipe_path.clone(),
            st.recipe_live_watch,
            st.recipe_error.clone(),
        )
    };
    ui.recipe_watch_toggle.set(watch_on);
    ui.sync_recipe_param_inputs(recipe);

    sections.push(label("DECLARATIVE RECIPE").caption().secondary().build());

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

    let reload_btn = button("Reload")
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
        .build();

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
        .build();

    let edit_src_btn = button("Edit Source")
        .variant(ButtonVariant::Ghost)
        .icon(icons::FILE_CODE)
        .on_click(clone!([state, ui], move || {
            ui.open_recipe_editor(&state);
        }))
        .build();

    let hero_cam_btn = Tooltip::new(
        "Save current 3D viewport angle as this recipe's default [camera] hero view on open & Reset (R)",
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
            .no_shrink(),
    )
    .build();

    sections.push(
        hstack([edit_src_btn, reload_btn, save_btn, spacer().build()])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );
    sections.push(
        hstack([hero_cam_btn, spacer().build()])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
    );

    sections.push(divider().build());
    sections.push(label("RECIPE PARAMETERS").caption().secondary().build());

    if recipe.params.is_empty() {
        sections.push(
            label("No tunable parameters declared in this recipe.")
                .caption()
                .secondary()
                .build(),
        );
    } else {
        let param_states: Vec<(String, String, f32, f32, f32, NumberInputState)> = {
            let map = ui.recipe_param_inputs.borrow();
            recipe
                .params
                .iter()
                .filter_map(|(key, param)| {
                    let st = map.get(key)?.clone();
                    let lo = param.min.unwrap_or(-1_000.0) as f32;
                    let hi = param.max.unwrap_or(1_000.0) as f32;
                    let step = param.step.unwrap_or(0.5).max(0.01) as f32;
                    Some((key.clone(), param.display_label(key), lo, hi, step, st))
                })
                .collect()
        };

        for (key, lbl, lo, hi, step, num_state) in param_states {
            let key_for_cb = key.clone();
            let input = number_input(&num_state)
                .key(format!("recipe-num-{key}"))
                .range(lo, hi)
                .step(step)
                .on_change(clone!([state, ui, key_for_cb], move |v| {
                    let mut st = state.borrow_mut();
                    if let Some(ref mut rec) = st.active_recipe
                        && let Some(slot) = rec.params.get_mut(&key_for_cb)
                    {
                        slot.value = f64::from(v);
                        st.request_rebuild(false);
                    }
                    drop(st);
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

    sections
}

/// Loads one of the built-in starter declarative recipes directly into the workbench.
pub fn load_starter_recipe_into_workbench(
    template: RecipeTemplate,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    ui.sync_recipe_editor_text(template.toml_source());
    if let Some(idx) = RecipeTemplate::ALL.iter().position(|&t| t == template) {
        ui.recipe_template_select.selected_signal().set(Some(idx));
    }
    let res = state
        .borrow_mut()
        .load_recipe_text(template.toml_source(), None, true);
    match res {
        Ok(rec) => {
            ui.preset_select.selected_signal().set(None);
            ui.sync_recipe_param_inputs(&rec);
            let _ = ui
                .toasts
                .success(format!("Loaded starter recipe '{}'.", rec.name));
            ui.bump_scene();
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
}

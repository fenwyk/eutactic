//! Live reactive **Guided Nanomachine Build Playbook** floating HUD (`Help → Guided Build Playbook`,
//! `⌘K → Start Guided Build`, or status-bar `Guide` toggle).
//!
//! Automatically watches real workbench state and checks off 5 core milestones from creating a
//! parametric machine through surface chemistry, clearance optimization, and physics/simulation export.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, Position, Radius, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon, icon_button, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi};

/// Builds the dismissible bottom-right **Guided Nanomachine Build** checklist HUD.
pub fn build_guided_playbook_hud(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    component(
        "viewport-guided-playbook",
        clone!([state, ui], move || {
            if !ui.playbook_open.get() {
                return View::new().key("viewport-playbook-hidden");
            }
            let _scene = ui.scene_rev.get();
            let _dark = ui.dark_mode.get();
            let tc = ThemeContext::current_theme().colors().clone();

            let (step1_machine, step2_3d_pick, step3_chemistry, step4_optimize, step5_verify) = {
                let st = state.borrow();
                let has_recipe = st.active_recipe.is_some();
                let has_chem = st.active_recipe.as_ref().is_some_and(|r| {
                    r.parts.iter().any(|p| {
                        !p.substitutions.is_empty()
                            || p.passivation
                                .as_ref()
                                .is_some_and(|pass| !pass.regions.is_empty())
                    })
                });
                let done_opt = st.playbook_optimized || st.design_sweep.is_some();
                let done_ver = st.playbook_verified
                    || st.trajectory.is_some()
                    || st.roundtrip_report.is_some();
                (
                    has_recipe,
                    st.playbook_picked_3d,
                    has_chem,
                    done_opt,
                    done_ver,
                )
            };

            let completed = [
                step1_machine,
                step2_3d_pick,
                step3_chemistry,
                step4_optimize,
                step5_verify,
            ]
            .into_iter()
            .filter(|&b| b)
            .count();

            let make_step_row =
                |idx: usize, done: bool, title: &'static str, hint: String, action: View| {
                    let check_col = if done { tc.success } else { tc.text_tertiary };
                    hstack([
                        icon(if done {
                            icons::CHECK_CIRCLE
                        } else {
                            icons::CROSSHAIR
                        })
                        .size(crate::theme::scaled_px(14.0))
                        .color(check_col)
                        .build()
                        .no_shrink(),
                        vstack([
                            label(title).caption().build(),
                            label(hint).caption().tertiary().build(),
                        ])
                        .gap(Space::Px(1.0))
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        action,
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .key(format!("playbook-step-{idx}"))
                    .fill_width()
                };

            let card = with_control_size(ControlSize::Small, || {
                let header = hstack([
                    label("GUIDED BUILD")
                        .caption()
                        .secondary()
                        .build()
                        .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    badge(format!("{completed} / 5"))
                        .variant(if completed == 5 {
                            BadgeVariant::Success
                        } else {
                            BadgeVariant::Info
                        })
                        .build()
                        .no_shrink(),
                    icon_button(icons::CLOSE, "Close Guided Build")
                        .on_click(clone!([ui], move || {
                            ui.playbook_open.set(false);
                        }))
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width();

                let go_1 = button("New")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        ui.open_new_machine_dialog(&state);
                    }))
                    .build()
                    .no_shrink();

                let go_2 = button("Focus")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let focused = {
                            let mut st = state.borrow_mut();
                            let pid_opt = st
                                .assembly
                                .parts
                                .get(1)
                                .or_else(|| st.assembly.parts.first())
                                .map(|p| p.id);
                            if let Some(pid) = pid_opt {
                                st.selected_part = Some(pid);
                                st.playbook_picked_3d = true;
                                st.focus_part(pid);
                                ui.sync_selected_part_inputs(&st);
                                true
                            } else {
                                false
                            }
                        };
                        if !focused {
                            let _ = ui.toasts.info("Add a part or atom first before focusing.");
                        }
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();

                let go_3 = button("Coat")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        let needs_fork = {
                            let mut st = state.borrow_mut();
                            if st.selected_part.is_none()
                                && let Some(first) = st.assembly.parts.first()
                            {
                                st.selected_part = Some(first.id);
                                ui.sync_selected_part_inputs(&st);
                            }
                            st.active_recipe.is_none() && !st.assembly.parts.is_empty()
                        };
                        if needs_fork {
                            let res = state.borrow_mut().fork_preset_as_editable_recipe();
                            if let Ok((name, toml)) = res {
                                ui.preset_select.selected_signal().set(None);
                                ui.sync_recipe_editor_text(&toml);
                                if let Some(ref rec) = state.borrow().active_recipe {
                                    ui.sync_recipe_param_inputs(rec);
                                }
                                ui.sync_selected_part_inputs(&state.borrow());
                                let _ = ui.toasts.info(format!(
                                    "Forked '{name}' as an editable recipe for surface coating."
                                ));
                            }
                        }
                        ui.sec_chemistry_open.set(true);
                        ui.sync_chemistry_preview(&state);
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();

                let go_4 = button("Sweep")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        ui.set_workbench_mode(WorkbenchMode::Design, &state);
                        ui.drawer_open.set(true);
                        ui.drawer_tab.set(6);
                        if ui.drawer_height.get_untracked() < 260.0 {
                            ui.drawer_height.set(280.0);
                        }
                    }))
                    .build()
                    .no_shrink();

                let go_5 = button("Relax")
                    .variant(ButtonVariant::Secondary)
                    .on_click(clone!([state, ui], move || {
                        state.borrow_mut().request_relax();
                        ui.bump_scene();
                    }))
                    .build()
                    .no_shrink();

                let _actions_rev = ui.actions.revision().get();
                let new_hint = crate::keybindings::label_with_shortcut(
                    "New Machine…",
                    &ui.actions,
                    crate::keybindings::FILE_NEW_MACHINE,
                );
                let fire_hint = crate::keybindings::label_with_shortcut(
                    "GPU FIRE",
                    &ui.actions,
                    crate::keybindings::PHYSICS_RELAX,
                );
                let unit = state.borrow().length_unit;
                vstack([
                    header,
                    divider().build(),
                    make_step_row(
                        0,
                        step1_machine,
                        "1. Create a Machine",
                        format!("{new_hint} or Fork preset"),
                        go_1,
                    ),
                    make_step_row(
                        1,
                        step2_3d_pick,
                        "2. Pick or Isolate in 3D",
                        "Click or Right-Click any 3D part".to_string(),
                        go_2,
                    ),
                    make_step_row(
                        2,
                        step3_chemistry,
                        "3. Passivate / Dope Surface",
                        "Preview 3D zone ring & cap bonds".to_string(),
                        go_3,
                    ),
                    make_step_row(
                        3,
                        step4_optimize,
                        "4. Optimize or Scale",
                        format!(
                            "Snap {}, Scale, or Design Sweep",
                            unit.format_angstrom(3.40)
                        ),
                        go_4,
                    ),
                    make_step_row(
                        4,
                        step5_verify,
                        "5. Verify & Export",
                        format!("{fire_hint} + LAMMPS / SAMSON"),
                        go_5,
                    ),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .padding(Space::Sm)
                .build()
                .key("viewport-guided-playbook-card")
                .with_style(move |s| {
                    s.width(292.0)
                        .background(tc.surface.with_alpha(0.95))
                        .border(1.0, tc.border)
                        .corner_radius(Radius::Md)
                })
            });

            View::new()
                .with_style(|s| s.position(Position::Absolute).bottom(12.0).right(12.0))
                .child(card)
        }),
    )
}

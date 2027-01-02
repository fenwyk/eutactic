//! Kinematic mate scrubber, cutaway planes, camera bookmarks, energetics, and 6×6 stiffness inspector sections.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::{EnergyBreakdown, PartStiffnessReport};
use lumina::{AlignItems, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, button, icon_button, select_with_state, slider, toggle,
    with_control_size,
};

use crate::icons;
use crate::platform_io;
use crate::state::{WorkbenchState, WorkbenchUi};

use super::{
    FORCE_MODEL_BASE_OPTIONS, FORCE_MODEL_CUSTOM_OPTIONS, ForceModelSnapshot, MateSnapshot, kv_row,
    section_heading, slice_row,
};

pub(super) fn build_kinematic_mate_section(
    mate_info: MateSnapshot,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    // Section 2: Kinematic Mate Scrubber (supports multi-mate selection)
    let MateSnapshot {
        active_idx: active_m_idx,
        mate_names,
        mate_name,
        value: val,
        min,
        max,
        unit_lbl,
    } = mate_info;
    {
        let axis_pinned =
            state.borrow().preferences.mate_gizmo_mode == crate::preferences::MateGizmoMode::Always;
        sections.push(divider().build());
        sections.push(
            hstack([
                section_heading("KINEMATIC MATE"),
                spacer().build(),
                Tooltip::new(crate::keybindings::label_with_shortcut(
                    "Pin 3D mate axis gizmo on or auto-hide when idle",
                    &ui.actions,
                    crate::keybindings::VIEW_MATE_GIZMO,
                ))
                .trigger(
                    button(if axis_pinned { "Axis On" } else { "Axis" })
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::AXIS)
                        .active(axis_pinned)
                        .on_click(clone!([state, ui], move || {
                            ui.toggle_mate_gizmo_with_toast(&state);
                        }))
                        .build()
                        .key("inspector-axis-gizmo-btn"),
                )
                .build(),
            ])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        if mate_names.len() > 1 {
            ui.mate_select.selected_signal().set(Some(active_m_idx));
            let mate_opts: Vec<&str> = mate_names.iter().map(String::as_str).collect();
            sections.push(
                select_with_state(&mate_opts, &ui.mate_select)
                    .label("Active kinematic mate")
                    .on_change(clone!([state, ui], move |idx, _| {
                        let mut st = state.borrow_mut();
                        st.active_mate_idx = idx;
                        st.view.active_mate_idx = idx;
                        st.pmf_curve = None;
                        st.pulse_mate_gizmo();
                        st.gpu_dirty = true;
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .fill_width(),
            );
        }
        if (ui.mate_val.get_untracked() - val as f32).abs() > 1e-4 {
            ui.mate_val.set(val as f32);
        }
        let min_f32 = min as f32;
        let max_f32 = max as f32;
        let scrubber_key = format!("inspector-mate-scrubber-{active_m_idx}-{mate_name}");
        sections.push(
            component(
                scrubber_key,
                clone!([state, ui, mate_name], move || {
                    with_control_size(ControlSize::Small, || {
                        let live = ui.mate_val.get();
                        let u = ui.length_unit.get();
                        let readout = if unit_lbl == "Å" {
                            u.format_angstrom(f64::from(live))
                        } else {
                            format!("{live:.1}{unit_lbl}")
                        };
                        vstack([
                            hstack([
                                label(&mate_name).caption().secondary().build(),
                                spacer().build(),
                                label(&readout).caption().monospace().tabular_nums().build(),
                            ])
                            .build()
                            .fill_width(),
                            slider(&ui.mate_val)
                                .key("inspector-mate-slider")
                                .label("Kinematic mate value")
                                .range(min_f32, max_f32)
                                .on_change(clone!([state, ui], move |v| {
                                    let paused_playback = {
                                        let mut st = state.borrow_mut();
                                        st.clamped_mate_index().is_some_and(|m_idx| {
                                            st.scrub_mate_scalar(m_idx, f64::from(v))
                                        })
                                    };
                                    if paused_playback {
                                        ui.bump_scene();
                                    }
                                }))
                                .build()
                                .fill_width(),
                        ])
                        .gap(Space::Xs)
                        .build()
                        .fill_width()
                    })
                }),
            )
            .fill_width(),
        );
    }

    sections
}

pub(super) fn build_cutaway_section(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    // Section 3: Cross-Section Cutaway Planes (collapsible accordion)
    sections.push(divider().build());
    let cut_open = ui.sec_cutaway_open.get();
    let cut_active = ui.slice_x.get() < 0.999
        || ui.slice_y.get() < 0.999
        || ui.slice_z.get() < 0.999
        || ui.hide_h_toggle.get();
    let cut_title = if cut_active {
        "CUTAWAY PLANES · Active"
    } else {
        "CUTAWAY PLANES"
    };
    sections.push(
        hstack([
            button(cut_title)
                .variant(ButtonVariant::Ghost)
                .icon(if cut_open {
                    icons::CHEVRON_DOWN
                } else {
                    icons::CHEVRON_RIGHT
                })
                .on_click(clone!([ui], move || {
                    ui.sec_cutaway_open
                        .set(!ui.sec_cutaway_open.get_untracked());
                }))
                .build()
                .key("cutaway-accordion-btn")
                .with_style(|s| {
                    s.flex_grow(1.0)
                        .min_width(0.0)
                        .justify(lumina::JustifyContent::Start)
                }),
            button("Reset")
                .variant(ButtonVariant::Ghost)
                .icon(icons::RESET)
                .on_click(clone!([state, ui], move || {
                    ui.slice_x.set(1.0);
                    ui.slice_y.set(1.0);
                    ui.slice_z.set(1.0);
                    ui.hide_h_toggle.set(false);
                    let mut st = state.borrow_mut();
                    st.view.slice_x = 1.0;
                    st.view.slice_y = 1.0;
                    st.view.slice_z = 1.0;
                    st.view.hide_hydrogens = false;
                    st.preferences.hide_hydrogens = false;
                    st.gpu_dirty = true;
                    st.save_preferences_if_enabled();
                    drop(st);
                    ui.bump_scene();
                }))
                .build()
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );
    if cut_open {
        sections.push(slice_row(
            "inspector-slice-x",
            "X slice",
            &ui.slice_x,
            clone!([state], move |v| {
                let mut st = state.borrow_mut();
                st.view.slice_x = v;
                if st.view.show_cutaway_frame {
                    st.gpu_dirty = true;
                }
            }),
        ));
        sections.push(slice_row(
            "inspector-slice-y",
            "Y slice",
            &ui.slice_y,
            clone!([state], move |v| {
                let mut st = state.borrow_mut();
                st.view.slice_y = v;
                if st.view.show_cutaway_frame {
                    st.gpu_dirty = true;
                }
            }),
        ));
        sections.push(slice_row(
            "inspector-slice-z",
            "Z slice",
            &ui.slice_z,
            clone!([state], move |v| {
                let mut st = state.borrow_mut();
                st.view.slice_z = v;
                if st.view.show_cutaway_frame {
                    st.gpu_dirty = true;
                }
            }),
        ));
        sections.push(
            hstack([
                label("Show cutaway frame")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&ui.show_cutaway_frame_toggle, "")
                    .a11y_label("Show cutaway frame")
                    .on_change(clone!([state, ui], move |enabled| {
                        state.borrow_mut().set_cutaway_frame(enabled);
                        ui.bump_scene();
                    }))
                    .build(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        sections.push(
            hstack([
                label("Slice housing only")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&ui.cut_housing_toggle, "")
                    .a11y_label("Slice housing only")
                    .on_change(clone!([state, ui], move |enabled| {
                        {
                            let mut st = state.borrow_mut();
                            st.view.cut_housing_only = enabled;
                            st.preferences.cut_housing_only = enabled;
                            st.save_preferences_if_enabled();
                        }
                        ui.bump_scene();
                    }))
                    .build(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        sections.push(
            hstack([
                label("Hide surface hydrogens")
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                toggle(&ui.hide_h_toggle, "")
                    .a11y_label("Hide surface hydrogens")
                    .on_change(clone!([state, ui], move |enabled| {
                        let mut st = state.borrow_mut();
                        st.view.hide_hydrogens = enabled;
                        st.preferences.hide_hydrogens = enabled;
                        st.gpu_dirty = true;
                        st.save_preferences_if_enabled();
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build(),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }

    sections
}

pub(super) fn build_camera_bookmarks_section(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    // Section 3b: Camera Bookmarks (persisted inside .eutactic project bundles)
    sections.push(divider().build());
    {
        let bookmarks: Vec<String> = state
            .borrow()
            .camera_bookmarks
            .iter()
            .map(|b| b.name.clone())
            .collect();
        let mut bm_rows: Vec<View> = vec![
            hstack([
                section_heading("CAMERA VIEWS"),
                spacer().build(),
                Tooltip::new(
                    "Open Studio Capture on the Camera Rail tab to author smooth keyframed flythrough videos",
                )
                .trigger(
                    button("Rail…")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::SPLINE_RAIL)
                        .on_click(clone!([state, ui], move || {
                            ui.open_camera_rail(&state);
                        }))
                        .build()
                        .key("inspector-camera-rail-btn")
                        .no_shrink(),
                )
                .build(),
                button("Save View")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FIT_VIEW)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        let next_n = st.camera_bookmarks.len() + 1;
                        let name = format!("View {next_n}");
                        st.add_camera_bookmark(name.clone());
                        drop(st);
                        let _ = ui.toasts.success(format!("Saved camera view '{name}'."));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("inspector-save-camera-view-btn")
                    .no_shrink(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ];
        if bookmarks.is_empty() {
            bm_rows.push(
                label("Save viewpoints to jump back or persist inside .eutactic projects.")
                    .caption()
                    .secondary()
                    .build(),
            );
        } else {
            for (idx, bm_name) in bookmarks.into_iter().enumerate() {
                let jump_name = bm_name.clone();
                bm_rows.push(
                    hstack([
                        button(bm_name)
                            .variant(ButtonVariant::Secondary)
                            .icon(icons::FIT_VIEW)
                            .on_click(clone!([state, ui, jump_name], move || {
                                if state.borrow_mut().jump_to_camera_bookmark(idx) {
                                    let _ = ui.toasts.info(format!("Jumped to '{jump_name}'."));
                                    ui.bump_scene();
                                }
                            }))
                            .build()
                            .with_style(|s| s.flex_grow(1.0).min_width(0.0))
                            .key(format!("inspector-camera-bookmark-{idx}")),
                        icon_button(icons::CLOSE, "Remove camera view")
                            .on_click(clone!([state, ui], move || {
                                if state.borrow_mut().remove_camera_bookmark(idx).is_some() {
                                    ui.bump_scene();
                                }
                            }))
                            .build()
                            .key(format!("inspector-camera-bookmark-del-{idx}")),
                    ])
                    .gap(Space::Xs)
                    .align(AlignItems::Center)
                    .build()
                    .fill_width(),
                );
            }
        }
        sections.push(
            vstack(bm_rows)
                .gap(Space::Xs)
                .build()
                .fill_width()
                .key("inspector-camera-bookmarks-card"),
        );
    }

    sections
}

pub(super) fn build_energetics_section(
    is_relaxed: bool,
    energy: EnergyBreakdown,
    force_model_info: ForceModelSnapshot,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    // Section 4: Force Model & Energetics Summary
    sections.push(divider().build());
    sections.push(section_heading(if is_relaxed {
        "ENERGETICS (RELAXED)"
    } else {
        "ENERGETICS (AS BUILT)"
    }));
    {
        let ForceModelSnapshot {
            has_custom,
            meta: fm_meta,
            desc: fm_desc,
            notice: fm_notice,
            warmstart_on,
            polar_charge_mode,
        } = force_model_info;
        let opts = if has_custom {
            FORCE_MODEL_CUSTOM_OPTIONS
        } else {
            FORCE_MODEL_BASE_OPTIONS
        };
        let mut fm_rows: Vec<View> = vec![
            hstack([
                label("Force model").caption().secondary().build(),
                spacer().build(),
                button("Load Weights…")
                    .variant(ButtonVariant::Ghost)
                    .icon(icons::FOLDER_OPEN)
                    .on_click(clone!([state, ui], move || {
                        let state = Rc::clone(&state);
                        let ui = ui.clone();
                        platform_io::open_delta_weights_file(move |result| match result {
                            Ok((name, bytes)) => {
                                ui.apply_custom_delta_bytes(name, &bytes, &state);
                            }
                            Err(err) => {
                                let _ = ui.toasts.error(err);
                            }
                        });
                    }))
                    .build(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
            select_with_state(opts, &ui.force_model_select)
                .label("Force model")
                .on_change(clone!([state, ui], move |idx, _| {
                    ui.select_force_model(idx, &state);
                }))
                .build()
                .fill_width(),
        ];
        if let Some(meta_txt) = fm_meta {
            fm_rows.push(
                label(meta_txt)
                    .caption()
                    .secondary()
                    .monospace()
                    .tabular_nums()
                    .build(),
            );
        }
        fm_rows.push(label(fm_desc).caption().secondary().wrap().build());
        if let Some(notice_txt) = fm_notice {
            fm_rows.push(
                lumina_ui::widgets::alert(notice_txt)
                    .variant(lumina_ui::widgets::AlertVariant::Warning)
                    .build()
                    .key("force-model-fallback-alert"),
            );
        }
        let warmstart_help = if warmstart_on {
            "Preconditions relaxation and live sculpting with a 13.5 KB equivariant stiffness network for faster convergence. Exact conservative forces still gate every step and stopping tolerance."
        } else {
            "Disabled — relaxation and sculpting run plain unpreconditioned FIRE directly on the active force model."
        };
        fm_rows.push(
                hstack([
                    Tooltip::new(
                        "Uses a compact equivariant local stiffness network to precondition FIRE relaxation and sculpting. Turn off anytime to run plain standard FIRE."
                            .to_string(),
                    )
                    .trigger(label("Neural FIRE warm-start").caption().secondary().build())
                    .build(),
                    spacer().build(),
                    toggle(&ui.fire_warmstart_toggle, "")
                        .a11y_label("Neural FIRE warm-start")
                        .on_change(clone!([state, ui], move |enabled| {
                            {
                                let mut st = state.borrow_mut();
                                st.use_neural_fire_warmstart = enabled;
                                st.preferences.use_neural_fire_warmstart = enabled;
                                st.save_preferences_if_enabled();
                            }
                            ui.prefs_fire_warmstart_toggle.set(enabled);
                            ui.bump_scene();
                        }))
                        .build()
                        .key("inspector-fire-warmstart-toggle"),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
        fm_rows.push(label(warmstart_help).caption().secondary().wrap().build());
        let polar_help = match polar_charge_mode {
            eutactic_phys::PartialChargeMode::Neural => {
                "15 KB PBE/def2-SVP DFT bond-transfer network predicts 3D polar surface dipoles across all 12 elements with exact per-part neutrality. Switch to Classic Gasteiger or Off anytime."
            }
            eutactic_phys::PartialChargeMode::Gasteiger => {
                "Legacy 1980 Gasteiger–Marsili topological partial charges (ignores 3D strain and surface dipole curvature)."
            }
            eutactic_phys::PartialChargeMode::Off => {
                "Disabled — zero partial charges (purely nonpolar van der Waals contact and fluid interactions)."
            }
        };
        fm_rows.push(
            hstack([
                Tooltip::new(eutactic_phys::POLAR_CHARGES_UI_EXPLANATION.to_string())
                    .trigger(label("Polar surface charges").caption().secondary().build())
                    .build(),
                spacer().build(),
                select_with_state(
                    eutactic_phys::PartialChargeMode::LABELS,
                    &ui.inspector_polar_charge_select,
                )
                .label("Polar surface charges")
                .on_change(clone!([state, ui], move |idx, _| {
                    let req = eutactic_phys::PartialChargeMode::from_index(idx);
                    let eff =
                        req.effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some());
                    {
                        let mut st = state.borrow_mut();
                        st.set_polar_charge_mode(eff);
                    }
                    ui.prefs_polar_charge_select
                        .selected_signal()
                        .set(Some(eff.index()));
                    ui.inspector_polar_charge_select
                        .selected_signal()
                        .set(Some(eff.index()));
                    ui.bump_scene();
                }))
                .build()
                .key("inspector-polar-charge-select"),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
        fm_rows.push(label(polar_help).caption().secondary().wrap().build());
        sections.push(
            vstack(fm_rows)
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .build()
                .fill_width()
                .key("force-model-section"),
        );
    }
    sections.push(kv_row("Total energy", format!("{:.1} eV", energy.total_ev)));
    sections.push(kv_row(
        "Bonds / Angles",
        format!("{:.1} / {:.1} eV", energy.bond_ev, energy.angle_ev),
    ));
    sections.push(kv_row("van der Waals", format!("{:.2} eV", energy.vdw_ev)));
    sections.push(kv_row(
        "Max force |F|",
        format!("{:.3} eV/Å", energy.max_force_ev_a),
    ));

    sections
}

pub(super) fn build_stiffness_section(
    stiffness_info: Option<&PartStiffnessReport>,
    is_busy: bool,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    let mut sections: Vec<View> = Vec::new();
    // Section 4b: General 6×6 Stiffness & 300 K Thermal Jitter Probe
    sections.push(divider().build());
    {
        let mut st_rows: Vec<View> = vec![
            hstack([
                section_heading("STIFFNESS & JITTER"),
                spacer().build(),
                button(if is_busy {
                    "Probing…"
                } else {
                    "Measure 6×6"
                })
                .variant(ButtonVariant::Ghost)
                .icon(icons::GAUGE)
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().request_stiffness_probe();
                    ui.bump_scene();
                }))
                .build(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        ];
        if let Some(rep) = stiffness_info {
            st_rows.push(kv_row(
                "Probed part",
                format!("{} ({}/6 DOFs)", rep.part_name, rep.constrained_dof_count),
            ));
            st_rows.push(kv_row(
                "Linear stiffness",
                format!(
                    "{:.1} / {:.1} / {:.1} N/m",
                    rep.translational_stiffness_npm[0],
                    rep.translational_stiffness_npm[1],
                    rep.translational_stiffness_npm[2]
                ),
            ));
            st_rows.push(kv_row(
                "Rotational stiffness",
                format!(
                    "{:.1} / {:.1} / {:.1} nN·nm",
                    rep.rotational_stiffness_nm_per_rad[0] * 1.0e18,
                    rep.rotational_stiffness_nm_per_rad[1] * 1.0e18,
                    rep.rotational_stiffness_nm_per_rad[2] * 1.0e18
                ),
            ));
            st_rows.push(kv_row(
                "300 K 3D jitter",
                format!("{:.2} pm", rep.rms_jitter_3d_nm * 1_000.0),
            ));
        } else {
            st_rows.push(
                label(
                    "Probe any part's 6×6 tangent stiffness tensor and 300 K equipartition jitter.",
                )
                .caption()
                .secondary()
                .build(),
            );
        }
        sections.push(
            vstack(st_rows)
                .gap(Space::Xs)
                .align(AlignItems::Stretch)
                .build()
                .fill_width()
                .key("stiffness-probe-section"),
        );
    }

    sections
}

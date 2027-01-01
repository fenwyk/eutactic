//! Interactive Trajectory playback, RMSD structural diffing, and thermal-jitter bottom drawer tab.

use std::cell::RefCell;
use std::rc::Rc;

use lumina::{AlignItems, JustifyContent, Overflow, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::{ThemeContext, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, icon_button, interactive_surface,
    slider, toggle, with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Builds the **Trajectory** tab body inside the bottom analysis drawer.
pub fn build_trajectory_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (
        traj_opt,
        active_idx,
        playing,
        unit,
        bond_diff,
        dyn_enabled,
        contact_gap_a,
        mate_rots,
        is_busy,
        has_atoms,
    ) = {
        let st = state.borrow();
        (
            st.trajectory.clone(),
            st.traj_frame,
            st.traj_playing,
            st.length_unit,
            st.frame_bond_diff.clone(),
            st.dynamic_bonds_enabled,
            st.traj_frame_contact_gap_a,
            st.traj_frame_mate_rotations.clone(),
            st.worker.is_busy(),
            !st.assembly.atoms.is_empty(),
        )
    };
    ui.dynamic_bonds_toggle.set(dyn_enabled);

    let load_btn = button("Load Trajectory…")
        .variant(ButtonVariant::Ghost)
        .icon(icons::FOLDER_OPEN)
        .on_click(clone!([state, ui], move || {
            ui.load_trajectory_via_dialog(&state);
        }))
        .build()
        .no_shrink();

    let Some(traj) = traj_opt else {
        let empty = with_control_size(ControlSize::Small, || {
            View::new()
                .key("traj-empty-hint")
                .with_style(|s| {
                    s.column()
                        .flex_grow(1.0)
                        .align(AlignItems::Center)
                        .justify(JustifyContent::Center)
                        .gap(Space::Sm)
                        .padding(Space::Md)
                })
                .children(vec![
                    label(
                        "Record a live relaxation or 300 K thermal trajectory, or import an external LAMMPS/DCD/GRO/XYZ trajectory.",
                    )
                    .caption()
                    .secondary()
                    .wrap()
                    .build(),
                    hstack([
                        button("Run Relax (FIRE)")
                            .variant(ButtonVariant::Primary)
                            .icon(icons::RELAX)
                            .disabled(is_busy || !has_atoms)
                            .on_click(clone!([state, ui], move || {
                                state.borrow_mut().request_relax();
                                ui.bump_scene();
                            }))
                            .build()
                            .no_shrink(),
                        button("Run 300 K MD")
                            .variant(ButtonVariant::Secondary)
                            .icon(icons::THERMOMETER)
                            .disabled(is_busy || !has_atoms)
                            .on_click(clone!([state, ui], move || {
                                state.borrow_mut().request_thermal_md();
                                ui.bump_scene();
                            }))
                            .build()
                            .no_shrink(),
                        load_btn,
                    ])
                    .gap(Space::Sm)
                    .align(AlignItems::Center)
                    .build(),
                ])
        });
        return empty;
    };

    let n_frames = traj.frames.len().max(1);
    let clamped_idx = active_idx.min(n_frames - 1);
    ui.traj_frame_sig.set(clamped_idx as f32);
    let active_frame = traj.frames.get(clamped_idx);
    let rmsd_str = active_frame.map_or_else(
        || unit.format_angstrom(0.0),
        |f| unit.format_angstrom(f.rmsd_angstrom),
    );
    let jitter_str = unit.format_angstrom(traj.max_atom_jitter_angstrom);
    let step_num = active_frame.map_or(0, |f| f.step);

    let rot_suffix = if mate_rots.is_empty() {
        String::new()
    } else {
        let parts: Vec<String> = mate_rots
            .iter()
            .map(|(n, deg)| format!("{n} {deg:+.1}°"))
            .collect();
        format!(" · {}", parts.join(" · "))
    };
    let summary = format!(
        "{} · Frame {} / {} (step {}) · RMSD {} · Peak jitter {}{}",
        traj.source,
        clamped_idx + 1,
        n_frames,
        step_num,
        rmsd_str,
        jitter_str,
        rot_suffix
    );

    let action_bar = with_control_size(ControlSize::Small, || {
        let prev_btn = Tooltip::new("Previous frame")
            .trigger(
                icon_button(icons::CHEVRON_LEFT, "Previous frame")
                    .disabled(clamped_idx == 0)
                    .on_click(clone!([state, ui], move || {
                        let target = clamped_idx.saturating_sub(1);
                        ui.traj_frame_sig.set(target as f32);
                        let mut st = state.borrow_mut();
                        st.traj_playing = false;
                        st.apply_trajectory_frame(target);
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("traj-prev-frame-btn")
                    .no_shrink(),
            )
            .build()
            .no_shrink();

        let next_btn = Tooltip::new("Next frame")
            .trigger(
                icon_button(icons::CHEVRON_RIGHT, "Next frame")
                    .disabled(clamped_idx + 1 >= n_frames)
                    .on_click(clone!([state, ui], move || {
                        let target = (clamped_idx + 1).min(n_frames.saturating_sub(1));
                        ui.traj_frame_sig.set(target as f32);
                        let mut st = state.borrow_mut();
                        st.traj_playing = false;
                        st.apply_trajectory_frame(target);
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("traj-next-frame-btn")
                    .no_shrink(),
            )
            .build()
            .no_shrink();

        let play_btn = button(if playing { "Pause" } else { "Play" })
            .variant(ButtonVariant::Primary)
            .icon(if playing { icons::PAUSE } else { icons::PLAY })
            .disabled(n_frames <= 1)
            .on_click(clone!([state, ui], move || {
                let mut st = state.borrow_mut();
                st.traj_playing = !st.traj_playing;
                st.last_traj_tick = web_time::Instant::now();
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let scrubber = slider(&ui.traj_frame_sig)
            .key("traj-frame-slider")
            .label("Trajectory frame")
            .range(0.0, (n_frames.saturating_sub(1)).max(1) as f32)
            .on_change(clone!([state, ui], move |v| {
                let idx = v.round().max(0.0) as usize;
                let changed = {
                    let mut st = state.borrow_mut();
                    let was_playing = st.traj_playing;
                    st.traj_playing = false;
                    if idx != st.traj_frame {
                        st.apply_trajectory_frame(idx);
                        true
                    } else {
                        was_playing
                    }
                };
                if changed {
                    ui.bump_scene();
                }
            }))
            .build()
            .with_style(|s| s.width(160.0).flex_shrink(0.0));

        let dyn_toggle = toggle(&ui.dynamic_bonds_toggle, "Dynamic bonds")
            .on_change(clone!([state, ui], move |enabled| {
                let mut st = state.borrow_mut();
                st.dynamic_bonds_enabled = enabled;
                st.ref_dynamic_bonds.clear();
                st.refresh_dynamic_bonds_for_active_frame();
                st.gpu_dirty = true;
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let video_btn =
            Tooltip::new("Open Studio Capture to render this trajectory as an MP4 or APNG video")
                .trigger(
                    button("Video…")
                        .variant(ButtonVariant::Ghost)
                        .icon(icons::FILM)
                        .on_click(clone!([ui], move || {
                            ui.studio_open.set(true);
                        }))
                        .build()
                        .no_shrink(),
                )
                .build()
                .no_shrink();

        let top_controls = hstack([
            play_btn,
            prev_btn,
            scrubber,
            next_btn,
            dyn_toggle,
            spacer().build(),
            video_btn,
            load_btn,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .padding_edges(Space::Xs, Space::Md, Space::Px(2.0), Space::Md)
        .build()
        .fill_width()
        .no_shrink();

        let mut meta_items: Vec<View> = Vec::new();
        if let Some(gap_a) = contact_gap_a {
            let (lbl, variant) = if gap_a < 1.80 {
                (
                    format!("Clash {}", unit.format_angstrom(gap_a)),
                    BadgeVariant::Error,
                )
            } else if gap_a <= 2.75 {
                (
                    format!("Contact {}", unit.format_angstrom(gap_a)),
                    BadgeVariant::Success,
                )
            } else {
                (
                    format!("Gap {}", unit.format_angstrom(gap_a)),
                    BadgeVariant::Warning,
                )
            };
            meta_items.push(badge(lbl).variant(variant).build().no_shrink());
        }
        if let Some(ref diff) = bond_diff {
            let n_formed = diff.formed.len();
            let n_broken = diff.broken.len();
            let b_variant = if n_formed > 0 || n_broken > 0 {
                BadgeVariant::Success
            } else {
                BadgeVariant::Default
            };
            meta_items.push(
                badge(format!(
                    "{} bonds (+{} / -{})",
                    diff.total_bonds, n_formed, n_broken
                ))
                .variant(b_variant)
                .build()
                .no_shrink(),
            );
        }
        meta_items.push(
            label(summary)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        );

        let meta_row = hstack(meta_items)
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .padding_edges(Space::Px(0.0), Space::Md, Space::Xs, Space::Md)
            .build()
            .fill_width()
            .no_shrink();

        vstack([top_controls, meta_row])
            .gap(Space::Px(2.0))
            .align(AlignItems::Stretch)
            .build()
            .fill_width()
            .no_shrink()
    });

    // Clickable RMSD evolution bar chart with uniform horizontal baseline alignment.
    let max_rmsd = traj
        .frames
        .iter()
        .map(|f| f.rmsd_angstrom)
        .fold(1e-6_f64, f64::max);
    let bar_tint = tinted_surface(tc.primary, tc.surface, 0.30, 0.0);
    let mut cols: Vec<View> = Vec::with_capacity(n_frames);
    for (idx, frame) in traj.frames.iter().enumerate() {
        let frac = (frame.rmsd_angstrom / max_rmsd).clamp(0.05, 1.0) as f32;
        let bar_h = (frac * 68.0).max(4.0);
        let fill = if idx == clamped_idx {
            tc.primary
        } else {
            bar_tint.background
        };
        let tick_lbl = if idx == 0 || idx == n_frames - 1 || idx == n_frames / 2 {
            format!("F{}", idx + 1)
        } else {
            String::new()
        };
        let spoken = format!(
            "Frame {} (step {}): RMSD {}",
            idx + 1,
            frame.step,
            unit.format_angstrom(frame.rmsd_angstrom)
        );
        let bar = View::new().with_style(move |s| {
            s.width_percent(100.0)
                .height(bar_h)
                .background(fill)
                .corner_radius(lumina::Radius::Sm)
        });
        let col_inner = vstack([
            spacer().build(),
            bar,
            label(tick_lbl)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .with_style(|s| s.height(16.0)),
        ])
        .gap(Space::Px(3.0))
        .align(AlignItems::Center)
        .build()
        .with_style(|s| s.height(94.0).width_percent(100.0));

        cols.push(
            Tooltip::new(spoken.clone())
                .trigger(
                    interactive_surface(col_inner)
                        .key(format!("traj-col-{idx}"))
                        .role(Role::Button)
                        .label(spoken)
                        .on_click(clone!([state, ui], move || {
                            ui.traj_frame_sig.set(idx as f32);
                            let mut st = state.borrow_mut();
                            st.traj_playing = false;
                            st.apply_trajectory_frame(idx);
                            drop(st);
                            ui.bump_scene();
                        }))
                        .build()
                        .fill_width(),
                )
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        );
    }

    let chart = hstack(cols)
        .gap(Space::Xs)
        .align(AlignItems::End)
        .padding_edges(Space::Xs, Space::Md, Space::Sm, Space::Md)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        });

    vstack([action_bar, chart])
        .gap(Space::Px(0.0))
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
}

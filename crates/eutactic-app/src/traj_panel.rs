//! Interactive Trajectory playback, RMSD structural diffing, and thermal-jitter bottom drawer tab.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_phys::parse_trajectory_bytes_auto;
use lumina::{AlignItems, JustifyContent, Overflow, Role, Space, View, clone};
use lumina_ui::layout::{hstack, label, spacer, vstack};
use lumina_ui::theme::{ThemeContext, tinted_surface};
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, interactive_surface, slider, toggle,
    with_control_size,
};

use crate::icons;
use crate::platform_io;
use crate::state::{WorkbenchState, WorkbenchUi};

/// Builds the **Trajectory** tab body inside the bottom analysis drawer.
pub fn build_trajectory_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let (traj_opt, active_idx, playing, unit, bond_diff, dyn_enabled) = {
        let st = state.borrow();
        (
            st.trajectory.clone(),
            st.traj_frame,
            st.traj_playing,
            st.length_unit,
            st.frame_bond_diff.clone(),
            st.dynamic_bonds_enabled,
        )
    };
    ui.dynamic_bonds_toggle.set(dyn_enabled);

    let load_btn = button("Load Trajectory…")
        .variant(ButtonVariant::Ghost)
        .icon(icons::FOLDER_OPEN)
        .on_click(clone!([state, ui], move || {
            match platform_io::open_trajectory_file() {
                Ok(Some((name, bytes))) => match parse_trajectory_bytes_auto(&name, &bytes) {
                    Ok(traj) => {
                        let n_frames = traj.frames.len();
                        let atom_mismatch = traj.frames.first().is_some_and(|f| {
                            f.positions.len() != state.borrow().assembly.atoms.len()
                        });
                        if atom_mismatch {
                            let _ = ui.toasts.error(format!(
                                "Trajectory '{name}' atom count does not match the active assembly."
                            ));
                        } else {
                            {
                                let mut st = state.borrow_mut();
                                st.trajectory = Some(traj);
                                st.traj_playing = false;
                                st.ref_dynamic_bonds.clear();
                                st.apply_trajectory_frame(0);
                            }
                            ui.traj_frame_sig.set(0.0);
                            let _ = ui.toasts.success(format!(
                                "Loaded trajectory '{name}' ({n_frames} frames)."
                            ));
                            ui.bump_scene();
                        }
                    }
                    Err(err) => {
                        let _ = ui.toasts.error(err.to_string());
                    }
                },
                Ok(None) => {}
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
        }))
        .build();

    let Some(traj) = traj_opt else {
        let top = with_control_size(ControlSize::Small, || {
            hstack([load_btn, spacer().build()])
                .gap(Space::Md)
                .align(AlignItems::Center)
                .padding_edges(Space::Sm, Space::Md, Space::Xs, Space::Md)
                .build()
                .no_shrink()
        });
        let empty = View::new()
            .key("traj-empty-hint")
            .with_style(|s| {
                s.column()
                    .flex_grow(1.0)
                    .align(AlignItems::Center)
                    .justify(JustifyContent::Center)
                    .padding(Space::Md)
            })
            .child(
                label(
                    "Run Relax (FIRE) to record an optimization trajectory, or click Load Trajectory… to import a LAMMPS dump or Extended XYZ file.",
                )
                .caption()
                .secondary()
                .build(),
            );
        return vstack([top, empty])
            .gap(Space::Px(0.0))
            .build()
            .with_style(|s| {
                s.flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .width_percent(100.0)
                    .overflow(Overflow::Hidden)
            });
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

    let summary = format!(
        "{} · Frame {} / {} (step {}) · RMSD {} · Peak jitter {}",
        traj.source,
        clamped_idx + 1,
        n_frames,
        step_num,
        rmsd_str,
        jitter_str
    );

    let action_bar = with_control_size(ControlSize::Small, || {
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
            .build();

        let scrubber = slider(&ui.traj_frame_sig)
            .range(0.0, (n_frames.saturating_sub(1)).max(1) as f32)
            .on_change(clone!([state, ui], move |v| {
                let idx = v.round().max(0.0) as usize;
                let mut st = state.borrow_mut();
                st.traj_playing = false;
                st.apply_trajectory_frame(idx);
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .with_style(|s| s.width(180.0).flex_shrink(0.0));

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

        let mut bar_items: Vec<View> = vec![play_btn, scrubber, load_btn, dyn_toggle];
        if let Some(ref diff) = bond_diff {
            let n_formed = diff.formed.len();
            let n_broken = diff.broken.len();
            let b_variant = if n_formed > 0 || n_broken > 0 {
                BadgeVariant::Success
            } else {
                BadgeVariant::Default
            };
            bar_items.push(
                badge(format!(
                    "{} bonds (+{} / -{})",
                    diff.total_bonds, n_formed, n_broken
                ))
                .variant(b_variant)
                .build()
                .no_shrink(),
            );
        }
        bar_items.push(
            label(summary)
                .caption()
                .secondary()
                .monospace()
                .tabular_nums()
                .build()
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        );

        hstack(bar_items)
            .gap(Space::Md)
            .align(AlignItems::Center)
            .padding_edges(Space::Sm, Space::Md, Space::Xs, Space::Md)
            .build()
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
                .with_style(|s| s.flex(1.0).min_width(0.0)),
        );
    }

    let chart = hstack(cols)
        .gap(Space::Px(3.0))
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

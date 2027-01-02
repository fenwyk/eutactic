//! M12 Interactive **Factory** bottom drawer tab (`AtomicCamPlan` + `MotifCache` + 6-DOF Workstation).
//!
//! Compiles a `>= 1,000`-atom passivated diamondoid part into a layer-by-layer mechanosynthetic
//! schedule, verifies every unique 2-hop surface motif live in reactive physics (`lmp_serial`
//! `CH.airebo` or localhost MLIP), and drives the 6-DOF Stewart workstation + rotary feedstock
//! carousel to grow the workpiece atom-by-atom with explicit **Live Reactive** vs
//! **Cached Verified Motif** provenance badges and quantitative Freitas–Merkle reliability telemetry.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{FactoryTarget, FactoryTargetKind};
use eutactic_core::CamStepOp;
use eutactic_phys::{ExecutionProvenance, ReactiveBackendKind};
use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::layout::{columns, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, badge, button, scroll_view, select_with_state,
    with_control_size,
};

use crate::icons;
use crate::state::{WorkbenchState, WorkbenchUi};

const TARGET_OPTIONS: &[&str] = &[
    "Active Assembly",
    "Diamondoid Rod (1,200+ atoms)",
    "Stepped Diamondoid Anvil (1,450+ atoms)",
];
const STIFFNESS_OPTIONS: &[&str] = &[
    "12 nm Arm (1.0×)",
    "20 nm Arm (0.35×)",
    "Degraded Arm (0.002×)",
];
const BACKEND_OPTIONS: &[&str] = &[
    ReactiveBackendKind::NeuralMechanosynth.display_name(),
    "LAMMPS REBO-2 (Local)",
    "Localhost MLIP Server",
];

/// Builds the **Factory** bottom drawer tab body (`drawer_tab == 8`).
pub fn build_factory_tab_body(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();
    let _hud_rev = ui.hud_rev.get();
    let _scene_rev = ui.scene_rev.get();

    let (
        is_busy,
        is_playing,
        has_plan,
        target_sel_mode,
        active_design_name,
        preflight,
        step_idx,
        total_steps,
        current_atoms,
        seed_atoms,
        target_atoms,
        current_layer,
        total_layers,
        active_record,
        recent_records,
        report_summary,
        cam_yield_info,
        factory_ood_warning,
    ) = {
        let mut st = state.borrow_mut();
        if st.factory_preflight.is_none() {
            st.refresh_factory_preflight();
        }
        let has_plan = st.factory_plan.is_some() && st.factory_report.is_some();
        let target_sel_mode = st.factory_target;
        let active_design_name = st.design_assembly_for_factory().name.clone();
        let preflight = st.factory_preflight.clone();
        let total_steps = st.factory_plan.as_ref().map_or(0, |p| p.steps.len());
        let seed_atoms = st.factory_plan.as_ref().map_or(0, |p| p.seed_atom_count);
        let target_atoms = st.factory_plan.as_ref().map_or(0, |p| p.target_atom_count);
        let total_layers = st
            .factory_plan
            .as_ref()
            .map_or(0, |p| p.additive_layer_count);
        let current_atoms = st
            .factory_workpiece
            .as_ref()
            .map_or(seed_atoms, |w| w.atoms.len());
        let active_record = st.factory_report.as_ref().and_then(|rep| {
            if st.factory_step_idx == 0 {
                rep.step_records.first().cloned()
            } else {
                rep.step_records
                    .get(st.factory_step_idx.saturating_sub(1))
                    .cloned()
            }
        });
        let current_layer = active_record
            .as_ref()
            .map_or(0, |r| r.layer_index + usize::from(st.factory_step_idx > 0));
        let recent_records = st
            .factory_report
            .as_ref()
            .map(|rep| {
                let end = st.factory_step_idx.min(rep.step_records.len());
                let start = end.saturating_sub(3);
                rep.step_records[start..end].to_vec()
            })
            .unwrap_or_default();
        let summary = st.factory_report.as_ref().map(|r| {
            (
                r.live_reactive_steps,
                r.cached_motif_steps,
                r.recharge_steps,
                r.unique_motifs_verified,
                r.cache_hit_rate,
                r.worst_step_error_prob,
                r.expected_yield_fraction,
                r.defect_count,
                r.final_drc_errors,
                r.total_energy_ev,
                r.simulated_time_ns,
                r.wall_ms,
            )
        });
        let cam_yield_info = st.factory_plan.as_ref().map(|p| {
            (
                p.yield_ranking_applied,
                p.advisory_expected_yield,
                p.advisory_raster_baseline_yield,
                p.advisory_high_risk_steps,
            )
        });
        let factory_ood_warning = st
            .factory_report
            .as_ref()
            .and_then(|r| r.ood_report.as_ref())
            .and_then(|o| o.warning.clone())
            .or_else(|| {
                st.factory_plan
                    .as_ref()
                    .and_then(|p| p.advisory_ood_warning.clone())
            });
        (
            st.worker.is_busy(),
            st.factory_playing,
            has_plan,
            target_sel_mode,
            active_design_name,
            preflight,
            st.factory_step_idx,
            total_steps,
            current_atoms,
            seed_atoms,
            target_atoms,
            current_layer,
            total_layers,
            active_record,
            recent_records,
            summary,
            cam_yield_info,
            factory_ood_warning,
        )
    };

    let can_compile_active = preflight.as_ref().is_none_or(|p| p.can_compile);
    let compile_disabled = is_busy || (target_sel_mode.is_active_assembly() && !can_compile_active);

    let controls = with_control_size(ControlSize::Small, || {
        let target_sel = select_with_state(TARGET_OPTIONS, &ui.factory_target_select)
            .label("Nanofactory target")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                let mut st = state.borrow_mut();
                match idx {
                    1 => {
                        st.factory_target = FactoryTarget::Preset {
                            kind: FactoryTargetKind::DiamondRod,
                        };
                        st.factory_target_kind = FactoryTargetKind::DiamondRod;
                    }
                    2 => {
                        st.factory_target = FactoryTarget::Preset {
                            kind: FactoryTargetKind::SteppedAnvil,
                        };
                        st.factory_target_kind = FactoryTargetKind::SteppedAnvil;
                    }
                    _ => {
                        st.factory_target = FactoryTarget::ActiveAssembly;
                        st.refresh_factory_preflight();
                    }
                }
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let stiff_sel = select_with_state(STIFFNESS_OPTIONS, &ui.factory_stiffness_select)
            .label("Manipulator stiffness")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                state.borrow_mut().factory_stiffness_idx = idx;
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let backend_sel = select_with_state(BACKEND_OPTIONS, &ui.mechanosynth_backend_select)
            .label("Reactive force backend")
            .in_toolbar()
            .on_change(clone!([state, ui], move |idx, _| {
                state.borrow_mut().mechanosynth_backend = ReactiveBackendKind::from_live_index(idx);
                ui.bump_scene();
            }))
            .build()
            .no_shrink();

        let compile_tip = if is_busy {
            "Wait for the active background job to finish before compiling."
        } else if target_sel_mode.is_active_assembly() && !can_compile_active {
            "Active assembly does not pass Factory preflight — select a preset target or adjust geometry."
        } else {
            "Compile a layer-by-layer atomic schedule and verify every unique surface motif live."
        };
        let compile_btn = Tooltip::new(compile_tip)
            .trigger(
                button(if is_busy {
                    "Verifying…"
                } else {
                    "Compile & Verify"
                })
                .variant(ButtonVariant::Primary)
                .icon(icons::FACTORY)
                .disabled(compile_disabled)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().request_factory_build();
                    ui.bump_scene();
                }))
                .build()
                .key("factory-compile-btn")
                .no_shrink(),
            )
            .build();

        let _actions_rev = ui.actions.revision().get();
        let play_tip = if !has_plan {
            "Click Compile & Verify first to generate an atomic build schedule.".to_owned()
        } else if is_playing {
            crate::keybindings::label_with_shortcut(
                "Pause additive build playback",
                &ui.actions,
                crate::keybindings::PHYSICS_PLAY_PAUSE,
            )
        } else {
            crate::keybindings::label_with_shortcut(
                "Animate layer-by-layer atomic assembly",
                &ui.actions,
                crate::keybindings::PHYSICS_PLAY_PAUSE,
            )
        };
        let play_btn = Tooltip::new(play_tip)
            .trigger(
                button(if is_playing { "Pause" } else { "Grow Part" })
                    .variant(if is_playing {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .icon(if is_playing {
                        icons::PAUSE
                    } else {
                        icons::PLAY
                    })
                    .disabled(!has_plan || is_busy)
                    .on_click(clone!([state, ui], move || {
                        let mut st = state.borrow_mut();
                        if st.factory_step_idx
                            >= st.factory_plan.as_ref().map_or(0, |p| p.steps.len())
                        {
                            st.reset_factory_to_seed();
                        }
                        st.factory_playing = !st.factory_playing;
                        if !st.factory_playing {
                            st.refresh_factory_drc();
                        }
                        st.machine_playing = false;
                        drop(st);
                        ui.bump_scene();
                    }))
                    .build()
                    .key("factory-play-btn")
                    .no_shrink(),
            )
            .build();

        let step_btn = Tooltip::new(if !has_plan {
            "Click Compile & Verify first to step through the schedule."
        } else if is_playing {
            "Pause playback to advance 25 steps at a time."
        } else {
            "Advance the additive build by 25 verified steps."
        })
        .trigger(
            button("Step +25")
                .variant(ButtonVariant::Ghost)
                .disabled(!has_plan || is_busy || is_playing)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().advance_factory_steps(25);
                    ui.bump_scene();
                }))
                .build()
                .no_shrink(),
        )
        .build();

        let complete_btn = Tooltip::new(if !has_plan {
            "Click Compile & Verify first to jump to the completed part."
        } else {
            "Jump immediately to the finished grown part."
        })
        .trigger(
            button("Finish")
                .variant(ButtonVariant::Ghost)
                .disabled(!has_plan || is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().jump_factory_to_end();
                    ui.bump_scene();
                }))
                .build()
                .key("factory-finish-btn")
                .no_shrink(),
        )
        .build();

        let reset_btn = Tooltip::new(if !has_plan {
            "Click Compile & Verify first to reset back to the starter seed."
        } else {
            "Rewind the workpiece back to the starting diamond seed."
        })
        .trigger(
            button("Reset Seed")
                .variant(ButtonVariant::Ghost)
                .icon(icons::RESET)
                .disabled(!has_plan || is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().reset_factory_to_seed();
                    ui.bump_scene();
                }))
                .build()
                .no_shrink(),
        )
        .build();

        let focus_tip_btn = Tooltip::new(if !has_plan {
            "Click Compile & Verify first to frame the active deposition tooltip."
        } else {
            "Frame the 3D camera onto the active deposition tooltip tip."
        })
        .trigger(
            button("Focus Tip")
                .variant(ButtonVariant::Ghost)
                .icon(icons::CROSSHAIR)
                .disabled(!has_plan || is_busy)
                .on_click(clone!([state, ui], move || {
                    state.borrow_mut().focus_factory_tip();
                    ui.bump_scene();
                }))
                .build()
                .key("factory-focus-tip-btn")
                .no_shrink(),
        )
        .build();

        let open_design_btn = Tooltip::new(if !has_plan {
            "Click Compile & Verify first to transfer the grown workpiece into Design mode."
        } else {
            "Open the grown workpiece in Design mode for editing, mating, or export."
        })
        .trigger(
            button("Open in Design")
                .variant(ButtonVariant::Secondary)
                .icon(icons::EMBLEM)
                .disabled(!has_plan || is_busy)
                .on_click(clone!([state, ui], move || {
                    ui.open_grown_part_in_design(&state);
                }))
                .build()
                .key("factory-open-in-design-btn")
                .no_shrink(),
        )
        .build();

        let speed_idx = ui.factory_speed_select.selected_signal().get().unwrap_or(1);
        let speed_seg = lumina_ui::widgets::segmented_control_controlled(
            &["1×", "10×", "50×"],
            Some(speed_idx),
            clone!([state, ui], move |idx| {
                ui.factory_speed_select.selected_signal().set(Some(idx));
                state.borrow_mut().factory_speed_idx = idx;
                ui.bump_scene();
            }),
        )
        .key("factory-speed-segmented")
        .label("Build playback speed")
        .build()
        .no_shrink();

        let row_setup = hstack([
            target_sel,
            stiff_sel,
            backend_sel,
            compile_btn,
            spacer().build(),
            open_design_btn,
            speed_seg,
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .padding_edges(Space::Xs, Space::Md, Space::Px(2.0), Space::Md)
        .build()
        .fill_width()
        .no_shrink();

        let row_transport = hstack([
            play_btn,
            step_btn,
            complete_btn,
            reset_btn,
            focus_tip_btn,
            spacer().build(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .padding_edges(Space::Px(0.0), Space::Md, Space::Xs, Space::Md)
        .build()
        .fill_width()
        .no_shrink();

        vstack([row_setup, row_transport])
            .gap(Space::Px(2.0))
            .align(AlignItems::Stretch)
            .build()
            .key("factory-controls-bar")
            .fill_width()
            .no_shrink()
    });

    // Optional inline Preflight Strip when targeting the user's Active Assembly.
    let preflight_banner: Option<View> = if target_sel_mode.is_active_assembly()
        && let Some(ref pf) = preflight
    {
        let align_badge = badge(if pf.is_cubic_diamond_001 {
            "(001) +Z Aligned"
        } else {
            "Tilt / Non-(001)"
        })
        .variant(if pf.is_cubic_diamond_001 {
            BadgeVariant::Success
        } else {
            BadgeVariant::Warning
        })
        .build()
        .no_shrink();

        let chamber_badge = badge(if pf.fits_workstation_chamber {
            "Fits Chamber"
        } else {
            "Exceeds Chamber"
        })
        .variant(if pf.fits_workstation_chamber {
            BadgeVariant::Success
        } else {
            BadgeVariant::Warning
        })
        .build()
        .no_shrink();

        let reach_badge = if !pf.unreachable_atom_indices.is_empty() {
            Some(
                badge(format!("{} Blocked", pf.unreachable_atom_indices.len()))
                    .variant(BadgeVariant::Error)
                    .build()
                    .no_shrink(),
            )
        } else if pf.overhang_warning_count > 0 {
            Some(
                badge(format!("{} Overhangs", pf.overhang_warning_count))
                    .variant(BadgeVariant::Warning)
                    .build()
                    .no_shrink(),
            )
        } else {
            None
        };

        let mut actions: Vec<View> = with_control_size(ControlSize::Small, || {
            let mut btns = Vec::new();
            let align_btn = button("Auto-Align (+Z)")
                .variant(if pf.is_cubic_diamond_001 {
                    ButtonVariant::Ghost
                } else {
                    ButtonVariant::Secondary
                })
                .disabled(is_busy)
                .on_click(clone!([state, ui], move || {
                    let changed = state.borrow_mut().auto_align_active_for_factory();
                    if changed {
                        let _ = ui.toasts.success(
                            "Aligned active assembly to cubic diamond (001) +Z on the build plate.",
                        );
                    } else {
                        let _ = ui
                            .toasts
                            .info("Active assembly is already seated flat on the +Z build plate.");
                    }
                    ui.bump_scene();
                }))
                .build()
                .key("factory-auto-align-btn")
                .no_shrink();
            btns.push(align_btn);

            if !pf.unreachable_atom_indices.is_empty() || pf.overhang_warning_count > 0 {
                let hl_btn = button("Highlight Unreachable")
                    .variant(ButtonVariant::Ghost)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        let count = state.borrow_mut().highlight_unreachable_factory_atoms();
                        let _ = ui.toasts.info(format!(
                            "Highlighted {count} blocked 5-axis surface site(s) in Atomic DFM +Z view."
                        ));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("factory-highlight-unreachable-btn")
                    .no_shrink();
                btns.push(hl_btn);
            }

            if !pf.can_compile || !pf.fits_workstation_chamber {
                let use_ex_btn = button("Use Diamondoid Rod Example")
                    .variant(ButtonVariant::Ghost)
                    .disabled(is_busy)
                    .on_click(clone!([state, ui], move || {
                        {
                            let mut st = state.borrow_mut();
                            st.factory_target = FactoryTarget::Preset {
                                kind: FactoryTargetKind::DiamondRod,
                            };
                            st.factory_target_kind = FactoryTargetKind::DiamondRod;
                        }
                        ui.factory_target_select.selected_signal().set(Some(1));
                        ui.bump_scene();
                    }))
                    .build()
                    .key("factory-use-example-btn")
                    .no_shrink();
                btns.push(use_ex_btn);
            }
            btns
        });

        let mut row_items: Vec<View> = vec![
            label(format!("Active Target: {active_design_name}"))
                .caption()
                .build()
                .no_shrink(),
            align_badge,
            chamber_badge,
        ];
        if let Some(rb) = reach_badge {
            row_items.push(rb);
        }
        row_items.push(label(&pf.summary).caption().secondary().build());
        row_items.push(spacer().build());
        row_items.append(&mut actions);

        Some(
            hstack(row_items)
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
                .build()
                .key("factory-preflight-bar")
                .with_style(move |s| {
                    s.background(tc.surface_elevated)
                        .border_bottom(1.0, tc.border)
                })
                .no_shrink(),
        )
    } else {
        None
    };

    // Card 1: Additive CAM Progress & Live Provenance Badge
    let pct = if total_steps > 0 {
        ((step_idx as f64) / (total_steps as f64) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let (prov_badge_text, prov_badge_var, op_summary_line) = if let Some(ref rec) = active_record {
        let var = match rec.provenance {
            ExecutionProvenance::LiveReactive { .. } => BadgeVariant::Success,
            ExecutionProvenance::CachedVerifiedMotif { .. } => BadgeVariant::Info,
            ExecutionProvenance::TooltipRecharge { .. } => BadgeVariant::Default,
        };
        let op_str = format_cam_op(rec.op);
        let detail = match &rec.provenance {
            ExecutionProvenance::LiveReactive {
                peak_force_nn,
                wall_ms,
                ..
            } => format!(
                "Step #{} · {op_str} · live REBO-2 ({peak_force_nn:.1} nN, {wall_ms:.0} ms)",
                rec.step_index + 1
            ),
            ExecutionProvenance::CachedVerifiedMotif {
                verified_at_step, ..
            } => format!(
                "Step #{} · {op_str} · verified at step #{}",
                rec.step_index + 1,
                verified_at_step + 1
            ),
            ExecutionProvenance::TooltipRecharge {
                tooltip,
                carousel_pocket,
            } => format!(
                "Step #{} · Recharge {} at carousel pocket #{}",
                rec.step_index + 1,
                tooltip.display_name(),
                carousel_pocket + 1
            ),
        };
        (rec.provenance.badge_label().to_string(), var, detail)
    } else {
        let backend_idx = ui
            .mechanosynth_backend_select
            .selected_signal()
            .get()
            .unwrap_or(0);
        let backend_name = BACKEND_OPTIONS
            .get(backend_idx)
            .copied()
            .unwrap_or("reactive physics");
        (
            "Ready".to_string(),
            BadgeVariant::Default,
            format!("Click Compile & Verify to run live motif verification via {backend_name}."),
        )
    };

    let progress_card = vstack([
        hstack([
            label("Additive CAM Progress")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(prov_badge_text)
                .variant(prov_badge_var)
                .build()
                .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        label(if has_plan {
            format!(
                "Layer {current_layer} / {total_layers} · Step {step_idx} / {total_steps} ({pct:.1}%)"
            )
        } else {
            "No compiled CAM plan loaded".to_string()
        })
        .caption()
        .monospace()
        .tabular_nums()
        .build(),
        label(if has_plan {
            format!("Workpiece: {current_atoms} atoms (seed {seed_atoms} → target {target_atoms})")
        } else {
            "Targets >= 1,000-atom passivated diamondoid parts with 0-error Atomic DRC.".to_string()
        })
        .caption()
        .secondary()
        .monospace()
        .tabular_nums()
        .build(),
        label(op_summary_line).caption().secondary().build(),
    ])
    .gap(Space::Xs)
    .padding(Space::Sm)
    .build()
    .key("factory-progress-card")
    .with_style(move |s| {
        s.flex_grow(1.1)
            .min_width(250.0)
            .background(tc.surface_elevated)
            .corner_radius(lumina::Radius::Sm)
            .border(1.0, tc.border)
    });

    // Card 2: Verified Motif Cache & Freitas–Merkle Reliability
    let (drc_badge_text, drc_badge_var, cache_line, reliability_line, defect_line) = if let Some(
        (
            live_n,
            cached_n,
            rech_n,
            unique_n,
            hit_rate,
            max_p,
            yield_f,
            defects,
            drc_err,
            _de,
            _t_ns,
            wall_ms,
        ),
    ) =
        report_summary
    {
        let clean = drc_err == 0 && defects == 0;
        (
            if clean {
                "0 DRC · 0 Defects".to_string()
            } else {
                format!("{defects} Defects · {drc_err} DRC")
            },
            if clean {
                BadgeVariant::Success
            } else {
                BadgeVariant::Error
            },
            format!(
                "{unique_n} live-verified motifs · {live_n} Live / {cached_n} Cached ({:.1}% hit) · {rech_n} recharges",
                hit_rate * 100.0
            ),
            format!(
                "Worst step error: {max_p:.2e} · Expected yield: {:.4}%",
                yield_f * 100.0
            ),
            format!("Verified live in LAMMPS AIREBO ({wall_ms:.0} ms) · Defects = {defects}"),
        )
    } else {
        (
            "Unverified".to_string(),
            BadgeVariant::Default,
            "Every unique 2-hop covalent motif is verified live in reactive physics.".to_string(),
            "Thermal placement error probability is audited per surface motif at 300 K."
                .to_string(),
            "Degraded arm stiffness fails live verification without caching.".to_string(),
        )
    };

    let cam_order_line = match cam_yield_info {
        Some((true, Some(adv_y), Some(base_y), hi_n)) => format!(
            "CAM order: Risk-ranked · advisory {:.1}% vs raster {:.1}% ({hi_n} elevated steps)",
            adv_y * 100.0,
            base_y * 100.0
        ),
        Some((false, Some(adv_y), _, hi_n)) => format!(
            "CAM order: Raster · advisory est. {:.1}% ({hi_n} elevated steps)",
            adv_y * 100.0
        ),
        Some((false, None, _, _)) => "CAM order: Raster (advisory yield predictor off)".to_string(),
        _ => "Live reactive verification governs all motif provenance.".to_string(),
    };

    let mut rel_children = vec![
        hstack([
            label("Motif Cache & Reliability")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(drc_badge_text)
                .variant(drc_badge_var)
                .build()
                .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
        label(cache_line)
            .caption()
            .monospace()
            .tabular_nums()
            .build(),
        label(reliability_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        label(defect_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
        label(cam_order_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
    ];
    if let Some(ref warn) = factory_ood_warning {
        rel_children.push(
            hstack([
                badge("Outside Trained Manifold")
                    .variant(BadgeVariant::Warning)
                    .build()
                    .no_shrink(),
                label(warn.as_str()).caption().build(),
            ])
            .gap(Space::Xs)
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        );
    }
    let reliability_card = vstack(rel_children)
        .gap(Space::Xs)
        .padding(Space::Sm)
        .build()
        .key("factory-reliability-card")
        .with_style(move |s| {
            s.flex_grow(1.15)
                .min_width(250.0)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    // Card 3: Live Reaction Log & Cumulative Energy / Time
    let mut log_children: Vec<View> = Vec::new();
    let (energy_badge, time_line) = if let Some((
        _live_n,
        _cached_n,
        _rech_n,
        _unique_n,
        _hit_rate,
        _max_p,
        _yield_f,
        _defects,
        _drc_err,
        de,
        t_ns,
        _wall_ms,
    )) = report_summary
    {
        (
            format!("ΔE {de:.1} eV"),
            format!("Cumulative time: {t_ns:.1} ns · Stewart 6-DOF + 6-pocket carousel"),
        )
    } else {
        (
            "0.0 eV".to_string(),
            "Cumulative reaction energy & nanosecond clock appear after verification.".to_string(),
        )
    };
    log_children.push(
        hstack([
            label("Reaction Log & Energy")
                .caption()
                .secondary()
                .build()
                .no_shrink(),
            spacer().build(),
            badge(energy_badge)
                .variant(BadgeVariant::Info)
                .build()
                .no_shrink(),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width(),
    );
    log_children.push(
        label(time_line)
            .caption()
            .secondary()
            .monospace()
            .tabular_nums()
            .build(),
    );
    if recent_records.is_empty() {
        log_children.push(
            label("Press Grow Part or Step +25 to watch layer-by-layer atomic growth.")
                .caption()
                .secondary()
                .build(),
        );
    } else {
        for rec in recent_records.iter().rev() {
            let line = format!(
                "#{} · {} · [{}] · {}",
                rec.step_index + 1,
                format_cam_op(rec.op),
                rec.provenance.badge_label(),
                if rec.succeeded { "OK" } else { "DEFECT" }
            );
            log_children.push(label(line).caption().monospace().tabular_nums().build());
        }
    }

    let log_card = vstack(log_children)
        .gap(Space::Px(3.0))
        .padding(Space::Sm)
        .build()
        .key("factory-log-card")
        .with_style(move |s| {
            s.flex_grow(1.0)
                .min_width(240.0)
                .background(tc.surface_elevated)
                .corner_radius(lumina::Radius::Sm)
                .border(1.0, tc.border)
        });

    let summary_row = columns([progress_card, reliability_card, log_card])
        .gap(Space::Sm)
        .build()
        .key("factory-summary-row")
        .with_style(|s| {
            s.flex_grow(1.0).min_width(0.0).padding_edges(
                Space::Xs,
                Space::Md,
                Space::Sm,
                Space::Md,
            )
        })
        .fill_width();

    let body_scroll = scroll_view(summary_row)
        .controller(&ui.factory_scroll)
        .key_prefix("factory-scroll")
        .fill()
        .build();

    let body_wrap = View::new()
        .with_style(|s| {
            s.column()
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
        .child(body_scroll);

    let mut root_children = vec![controls];
    if let Some(banner) = preflight_banner {
        root_children.push(banner);
    }
    root_children.push(body_wrap);

    vstack(root_children)
        .gap(Space::None)
        .build()
        .with_style(|s| {
            s.flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .width_percent(100.0)
                .overflow(Overflow::Hidden)
        })
}

fn format_cam_op(op: CamStepOp) -> &'static str {
    match op {
        CamStepOp::AbstractHydrogen => "H-Abstraction",
        CamStepOp::DepositDimer { carbon_count: 2 } => "C₂ Dimer Deposit",
        CamStepOp::DepositDimer { .. } => "C Epitaxial Deposit",
        CamStepOp::DonateHydrogen => "H-Donation",
        CamStepOp::RechargeTooltip { .. } => "Carousel Recharge",
    }
}

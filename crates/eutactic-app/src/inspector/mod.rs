//! Dense right-side Inspector pane following `docs/UI_DESIGN_SYSTEM.md`.

mod controls;
mod presets_params;
mod selection;

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{AssemblyRecipe, PresetParams};
use eutactic_core::{
    AtomFlags, CaliperMeasurement, Element, Hybridization, ImportSummary, measure_caliper,
};
use eutactic_phys::{EnergyBreakdown, PartStiffnessReport, PartialChargeMode};
use glam::DVec3;
use lumina::{AlignItems, Overflow, Space, View, clone};
use lumina_ui::component;
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::Tooltip;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ButtonVariant, ControlSize, NumberInputState, button, number_input, scroll_view,
    select_with_state, slider, toggle, with_control_size,
};

use crate::icons;
use crate::recipe_inspector::build_recipe_inspector_sections;
use crate::state::{
    ForceModelKind, LengthUnit, WorkbenchMode, WorkbenchState, WorkbenchUi, format_count,
    idx_to_passivant,
};

const PASSIVANT_OPTIONS: &[&str] = &[
    "Hydrogen (H)",
    "Fluorine (F)",
    "Chlorine (Cl)",
    "Bare active site",
];
pub(super) const GROUP_OPTIONS: &[&str] = &[
    "Hydrogen (–H)",
    "Fluorine (–F)",
    "Chlorine (–Cl)",
    "Hydroxyl (–OH)",
    "Thiol (–SH)",
    "Methyl (–CH₃)",
];
pub(super) const MOTIF_OPTIONS: &[&str] = &[
    "Adamantane Cage (C₁₀H₁₅)",
    "Diamantane Cage (C₁₄H₁₉)",
    "DCB6Ge Dimer Tooltip (GeC₂)",
    "Ethynyl Radical Tip (–C≡C•)",
    "Ortho-Benzyne Carrier (C₆H₃)",
    "Armchair (5,5) CNT Stub",
    "Alkyne Rigid Linker (–C₄H)",
    "Fluorosilane Anchor (–SiF₃)",
];
pub(super) const FORCE_MODEL_BASE_OPTIONS: &[&str] = &[
    "UFF Baseline",
    "Two-Scale Δ-NN (AIREBO C/H)",
    "Two-Scale Δ-NN (DFT 9-Elem)",
];
pub(super) const FORCE_MODEL_CUSTOM_OPTIONS: &[&str] = &[
    "UFF Baseline",
    "Two-Scale Δ-NN (AIREBO C/H)",
    "Two-Scale Δ-NN (DFT 9-Elem)",
    "Custom Δ-NN Weights",
];
pub(super) const TRANSMUTE_ELEMENT_OPTIONS: &[&str] = &[
    "Carbon (C)",
    "Hydrogen (H)",
    "Silicon (Si)",
    "Germanium (Ge)",
    "Nitrogen (N)",
    "Oxygen (O)",
    "Fluorine (F)",
    "Sulfur (S)",
    "Phosphorus (P)",
    "Aluminum (Al)",
    "Boron (B)",
    "Chlorine (Cl)",
];

pub(super) struct MateSnapshot {
    pub active_idx: usize,
    pub mate_names: Vec<String>,
    pub mate_name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub unit_lbl: &'static str,
}

pub(super) struct SelectedAtomSnapshot {
    pub idx: usize,
    pub part_id: u16,
    pub element: Element,
    pub hybridization: Hybridization,
    pub bonds: usize,
    pub target_valence: usize,
    pub flags: AtomFlags,
    pub part_name: String,
    pub pos: DVec3,
    pub clearance: Option<f32>,
    pub strain_ev: f32,
    pub force_mag: f32,
    pub charge_e: f32,
    pub charge_lbl: &'static str,
}

pub(super) struct EditContextSnapshot {
    pub edit_ids: Vec<usize>,
    pub is_batch_sel: bool,
    pub any_frozen: bool,
    pub any_active: bool,
    pub pair_bond_info: Option<(usize, usize, bool)>,
    pub undo_len: usize,
    pub redo_len: usize,
}

pub(super) struct ForceModelSnapshot {
    pub has_custom: bool,
    pub meta: Option<String>,
    pub desc: &'static str,
    pub notice: Option<String>,
    pub warmstart_on: bool,
    pub polar_charge_mode: PartialChargeMode,
}

struct FactoryContextSnapshot {
    target_name: String,
    cur_atoms: usize,
    tgt_atoms: usize,
    step_idx: usize,
    total_steps: usize,
    unique_motifs: usize,
    hit_pct: f64,
    yield_pct: f64,
    defects: usize,
}

struct InspectorSnapshot {
    params: PresetParams,
    active_recipe: Option<AssemblyRecipe>,
    import_summary: (Option<ImportSummary>, Option<String>),
    unit: LengthUnit,
    mate: Option<MateSnapshot>,
    selected_atom: Option<SelectedAtomSnapshot>,
    caliper_ids: Vec<usize>,
    caliper_meas: Option<CaliperMeasurement>,
    edit_context: EditContextSnapshot,
    error_msg: Option<String>,
    energy: EnergyBreakdown,
    is_relaxed: bool,
    force_model: ForceModelSnapshot,
    stiffness_report: Option<PartStiffnessReport>,
    factory_ctx: Option<FactoryContextSnapshot>,
    is_busy: bool,
}

fn capture_inspector_snapshot(state: &Rc<RefCell<WorkbenchState>>) -> InspectorSnapshot {
    if state.borrow().view.selected_atom.is_some() {
        state.borrow_mut().ensure_partial_charges();
    }
    let st = state.borrow();
    let active_m_idx = st.clamped_mate_index().unwrap_or(0);
    let mate_names: Vec<String> = st
        .assembly
        .mates
        .iter()
        .map(|m| m.name().to_string())
        .collect();
    let mate = st.assembly.mates.get(active_m_idx).and_then(|m| {
        m.scalar_range()
            .map(|(val, min, max, unit_lbl)| MateSnapshot {
                active_idx: active_m_idx,
                mate_names,
                mate_name: m.name().to_string(),
                value: val,
                min,
                max,
                unit_lbl,
            })
    });
    let selected_atom = st.view.selected_atom.and_then(|idx| {
        let a = st.assembly.atoms.get(idx)?;
        let pos = st.assembly.posed_atom_position(idx)?;
        let clearance = st
            .drc
            .per_atom_clearance_angstrom
            .get(idx)
            .copied()
            .filter(|c| c.is_finite());
        let strain_ev = st.per_atom_strain_ev.get(idx).copied().unwrap_or(0.0);
        let force_mag = st.per_atom_force_mag.get(idx).copied().unwrap_or(0.0);
        let charge_e = st.cached_partial_charges.get(idx).copied().unwrap_or(0.0);
        let charge_lbl = st.polar_charge_mode.short_label();
        Some(SelectedAtomSnapshot {
            idx,
            part_id: a.part_id,
            element: a.element,
            hybridization: a.hybridization,
            bonds: a.bond_count(),
            target_valence: a.target_valence(),
            flags: a.flags,
            part_name: st.assembly.part_name(a.part_id).to_string(),
            pos,
            clearance,
            strain_ev,
            force_mag,
            charge_e,
            charge_lbl,
        })
    });
    let caliper_meas = measure_caliper(&st.assembly, &st.caliper_atoms);
    let caliper_ids = st.caliper_atoms.clone();
    let edit_ids = st.active_edit_atoms();
    let is_batch_sel = !st.batch_selected_atoms.is_empty();
    let any_frozen = edit_ids.iter().any(|&i| {
        st.assembly
            .atoms
            .get(i)
            .is_some_and(|a| a.flags.contains(AtomFlags::FROZEN))
    });
    let any_active = edit_ids.iter().any(|&i| {
        st.assembly
            .atoms
            .get(i)
            .is_some_and(|a| a.flags.contains(AtomFlags::ACTIVE_SITE))
    });
    let pair_bond_info = if caliper_ids.len() == 2 {
        let a = caliper_ids[0];
        let b = caliper_ids[1];
        let bonded = st
            .assembly
            .atoms
            .get(a)
            .is_some_and(|at| at.bonds.iter().any(|bn| bn.target() == b));
        Some((a, b, bonded))
    } else {
        None
    };
    let edit_context = EditContextSnapshot {
        edit_ids,
        is_batch_sel,
        any_frozen,
        any_active,
        pair_bond_info,
        undo_len: st.undo_stack.len(),
        redo_len: st.redo_stack.len(),
    };
    let (fm_meta, fm_desc) = match st.force_model {
        ForceModelKind::UffBaseline => (
            None,
            "Classical analytical UFF bonds, angles, and shifted-force Lennard-Jones (no neural weights active).",
        ),
        ForceModelKind::BundledAireboDelta => (
            st.bundled_delta.as_ref().map(|d| {
                format!(
                    "{} · {} params",
                    d.supported_species_label(),
                    format_count(d.parameter_count())
                )
            }),
            "Conservative two-scale neural residual layered on UFF for hydrocarbon diamondoids and CNTs. Switch to UFF Baseline to turn off.",
        ),
        ForceModelKind::BundledDftHeteroDelta => (
            st.bundled_dft_delta.as_ref().map(|d| {
                format!(
                    "{} · {} params (ORB-v3 + PBE-D3)",
                    d.supported_species_label(),
                    format_count(d.parameter_count())
                )
            }),
            "Conservative 9-element DFT-class neural residual layered on UFF for heteroatomic mechanisms. Switch to UFF Baseline to turn off.",
        ),
        ForceModelKind::CustomDelta => (
            st.custom_delta.as_ref().map(|d| {
                let lbl = st.custom_delta_label.as_deref().unwrap_or(&d.metadata.name);
                format!(
                    "{lbl} ({}, {} params)",
                    d.supported_species_label(),
                    format_count(d.parameter_count())
                )
            }),
            "Custom conservative two-scale neural residual layered on UFF. Switch to UFF Baseline to turn off.",
        ),
    };
    let force_model = ForceModelSnapshot {
        has_custom: st.custom_delta.is_some(),
        meta: fm_meta,
        desc: fm_desc,
        notice: st.force_model_notice.clone(),
        warmstart_on: st.use_neural_fire_warmstart,
        polar_charge_mode: st.polar_charge_mode,
    };
    let factory_ctx = if st.factory_scene_mounted {
        Some(FactoryContextSnapshot {
            target_name: st
                .factory_plan
                .as_ref()
                .map_or_else(|| "Diamondoid Part".to_string(), |p| p.part_name.clone()),
            cur_atoms: st.factory_workpiece.as_ref().map_or(0, |w| w.atoms.len()),
            tgt_atoms: st.factory_plan.as_ref().map_or(0, |p| p.target_atom_count),
            step_idx: st.factory_step_idx,
            total_steps: st.factory_plan.as_ref().map_or(0, |p| p.steps.len()),
            unique_motifs: st
                .factory_report
                .as_ref()
                .map_or(0, |r| r.unique_motifs_verified),
            hit_pct: st
                .factory_report
                .as_ref()
                .map_or(0.0, |r| r.cache_hit_rate * 100.0),
            yield_pct: st
                .factory_report
                .as_ref()
                .map_or(100.0, |r| r.expected_yield_fraction * 100.0),
            defects: st.factory_report.as_ref().map_or(0, |r| r.defect_count),
        })
    } else {
        None
    };

    InspectorSnapshot {
        params: st.params,
        active_recipe: st.active_recipe.clone(),
        import_summary: (
            st.last_import_summary.clone(),
            st.last_import_filename.clone(),
        ),
        unit: st.length_unit,
        mate,
        selected_atom,
        caliper_ids,
        caliper_meas,
        edit_context,
        error_msg: st.build_error.clone(),
        energy: st.energy,
        is_relaxed: st.is_relaxed,
        force_model,
        stiffness_report: st.stiffness_report.clone(),
        factory_ctx,
        is_busy: st.worker.is_busy(),
    }
}

pub(super) fn make_caliper_toggle_btn(
    ui: &WorkbenchUi,
    caliper_mode: bool,
    caliper_tip: &str,
) -> View {
    Tooltip::new(caliper_tip.to_string())
        .trigger(
            button(if caliper_mode {
                "Caliper On"
            } else {
                "Caliper"
            })
            .variant(ButtonVariant::Ghost)
            .icon(icons::RULER)
            .active(caliper_mode)
            .on_click(clone!([ui], move || {
                let next = !ui.caliper_mode.get_untracked();
                ui.caliper_mode.set(next);
                ui.bump_scene();
            }))
            .build(),
        )
        .build()
}

fn build_factory_overview_sections(
    ctx: &FactoryContextSnapshot,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Vec<View> {
    vec![
        section_heading("ADDITIVE NANOFACTORY"),
        kv_row("Target part", ctx.target_name.clone()),
        kv_row(
            "Workstation",
            "17-part Stewart + Tooltip + Chuck".to_string(),
        ),
        kv_row(
            "Workpiece",
            format!(
                "{} / {} atoms",
                format_count(ctx.cur_atoms),
                format_count(ctx.tgt_atoms)
            ),
        ),
        kv_row(
            "CAM progress",
            format!(
                "{} / {} steps",
                format_count(ctx.step_idx),
                format_count(ctx.total_steps)
            ),
        ),
        kv_row(
            "Motif cache",
            format!("{} live · {:.1}% hit", ctx.unique_motifs, ctx.hit_pct),
        ),
        kv_row(
            "Reliability",
            format!("{:.4}% yield · {} defects", ctx.yield_pct, ctx.defects),
        ),
        button("Return to Design Preset")
            .variant(ButtonVariant::Ghost)
            .icon(icons::RESET)
            .on_click(clone!([state, ui], move || {
                ui.set_workbench_mode(WorkbenchMode::Design, &state);
            }))
            .build()
            .key("inspector-exit-factory-btn")
            .fill_width(),
    ]
}

fn build_imported_structure_sections(
    imp: &ImportSummary,
    import_filename: Option<&str>,
) -> Vec<View> {
    let mut rows = vec![section_heading("IMPORTED STRUCTURE")];
    if let Some(fname) = import_filename {
        rows.push(kv_row("File", fname.to_string()));
    }
    rows.push(kv_row("Format", imp.format.display_name().to_string()));
    rows.push(kv_row("Atoms", format_count(imp.atom_count)));
    rows.push(kv_row(
        "Covalent bonds",
        format!(
            "{} ({})",
            format_count(imp.bond_count),
            if imp.bonds_inferred {
                "inferred"
            } else {
                "explicit"
            }
        ),
    ));
    rows.push(kv_row("Subassemblies", format!("{}", imp.part_count)));
    if imp.skipped_bondpoints > 0 {
        rows.push(kv_row(
            "Open bondpoints skipped",
            format!("{}", imp.skipped_bondpoints),
        ));
    }
    rows
}

/// Builds the right-hand parametric inspector, cutaway controls, kinematic mate scrubber,
/// and selected-atom properties card.
pub fn build_inspector_pane(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let theme = ThemeContext::current_theme();
    let tc = theme.colors();

    let is_simple = ui.workspace_profile.get().is_simple();
    let header_title = if is_simple { "Builder" } else { "Inspector" };
    let header = hstack([
        label(header_title)
            .subheading()
            .build()
            .role(lumina::Role::Heading { level: 2 })
            .label(header_title),
        spacer().build(),
    ])
    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
    .build()
    .no_shrink();

    let body = with_control_size(ControlSize::Small, || {
        if is_simple {
            let _ = ui.hud_rev.get();
            let simple_sections =
                crate::freehand_author::build_simple_inspector_sections(state, ui);
            return vstack(simple_sections)
                .gap(Space::Sm)
                .align(AlignItems::Stretch)
                .padding(Space::Md)
                .build()
                .fill_width()
                .key("simple-inspector-content");
        }

        let (is_shape_fill_active, is_box_select_active, is_sculpt_active, has_named_selections) = {
            let st = state.borrow();
            (
                st.transform_gizmo_mode == crate::renderer::TransformGizmoMode::ShapeFill,
                st.transform_gizmo_mode == crate::renderer::TransformGizmoMode::BoxSelect,
                st.transform_gizmo_mode == crate::renderer::TransformGizmoMode::Sculpt,
                !st.named_selections.is_empty(),
            )
        };
        if ui.workbench_mode.get() == WorkbenchMode::Factory
            || is_shape_fill_active
            || is_box_select_active
            || is_sculpt_active
            || has_named_selections
        {
            let _ = ui.hud_rev.get();
        }

        let mut sections: Vec<View> = Vec::new();
        if is_shape_fill_active {
            sections.extend(crate::freehand_author::build_shape_fill_inspector_card(
                state, ui,
            ));
            sections.push(divider().build());
        }

        let snap = capture_inspector_snapshot(state);
        if let Some(msg) = snap.error_msg {
            sections.push(
                lumina_ui::widgets::alert(msg)
                    .variant(lumina_ui::widgets::AlertVariant::Error)
                    .build(),
            );
        }

        let caliper_mode = ui.caliper_mode.get();
        let _actions_rev = ui.actions.revision().get();
        let caliper_tip = crate::keybindings::label_with_shortcut(
            "Toggle click-to-measure 3D caliper mode",
            &ui.actions,
            crate::keybindings::VIEW_CALIPER,
        );

        let has_active_atom_selection = snap.selected_atom.is_some()
            || !snap.edit_context.edit_ids.is_empty()
            || !snap.caliper_ids.is_empty();
        if is_sculpt_active && !has_active_atom_selection {
            sections.extend(build_sculpt_motif_guide_card(ui));
            sections.push(divider().build());
        }
        if is_box_select_active || has_active_atom_selection || has_named_selections {
            sections.extend(
                crate::selection_query::build_composable_selection_inspector_card(state, ui, false),
            );
            sections.push(divider().build());
        }
        let has_history_only = !has_active_atom_selection
            && (snap.edit_context.undo_len > 0 || snap.edit_context.redo_len > 0);
        if has_active_atom_selection || has_history_only {
            sections.extend(selection::build_selection_and_edit_sections(
                state,
                ui,
                snap.unit,
                has_active_atom_selection,
                snap.selected_atom,
                snap.caliper_ids,
                snap.caliper_meas,
                snap.edit_context,
                snap.is_busy,
                caliper_mode,
                &caliper_tip,
            ));
            sections.push(divider().build());
        }

        if let Some(ref factory_ctx) = snap.factory_ctx {
            sections.extend(build_factory_overview_sections(factory_ctx, state, ui));
        } else if let Some(ref recipe) = snap.active_recipe {
            sections.extend(build_recipe_inspector_sections(recipe, state, ui));
        } else if let (Some(ref imp), ref import_filename) = snap.import_summary {
            sections.extend(build_imported_structure_sections(
                imp,
                import_filename.as_deref(),
            ));
        } else {
            sections.extend(presets_params::build_preset_params_sections(
                snap.params,
                snap.unit,
                snap.is_busy,
                state,
                ui,
            ));
        }

        if snap.factory_ctx.is_none() {
            sections.extend(crate::cad_author_panel::build_visual_cad_and_mate_sections(
                state, ui,
            ));
        }

        if let Some(mate_info) = snap.mate {
            sections.extend(controls::build_kinematic_mate_section(mate_info, state, ui));
        }
        sections.extend(controls::build_cutaway_section(state, ui));
        sections.extend(controls::build_camera_bookmarks_section(state, ui));
        sections.extend(controls::build_energetics_section(
            snap.is_relaxed,
            snap.energy,
            snap.force_model,
            state,
            ui,
        ));
        sections.extend(controls::build_stiffness_section(
            snap.stiffness_report.as_ref(),
            snap.is_busy,
            state,
            ui,
        ));

        if !has_active_atom_selection {
            sections.push(divider().build());
            sections.push(
                hstack([
                    section_heading("SELECTED ATOM"),
                    spacer().build(),
                    make_caliper_toggle_btn(ui, caliper_mode, &caliper_tip),
                ])
                .align(AlignItems::Center)
                .build()
                .fill_width(),
            );
            sections.push(
                label(
                    "Click any atom to inspect or edit it. Enable Caliper (C) or Shift+Click 2–4 atoms to measure.",
                )
                .caption()
                .secondary()
                .build(),
            );
        }

        vstack(sections)
            .gap(Space::Sm)
            .align(AlignItems::Stretch)
            .padding(Space::Md)
            .build()
            .fill_width()
    });

    let scroller = scroll_view(body)
        .controller(&ui.inspector_scroll)
        .key_prefix("inspector-scroll")
        .fill()
        .build();
    let scroller_wrap = View::new()
        .with_style(|s| {
            s.column()
                .align(AlignItems::Stretch)
                .width_percent(100.0)
                .flex_grow(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        })
        .child(scroller);

    vstack([header, divider().build(), scroller_wrap])
        .gap(Space::Px(0.0))
        .align(AlignItems::Stretch)
        .build()
        .with_style(move |s| {
            s.background(tc.surface)
                .width_percent(100.0)
                .height_percent(100.0)
                .min_width(0.0)
                .overflow(Overflow::Hidden)
        })
}

pub(super) fn section_heading(text: &str) -> View {
    label(text)
        .caption()
        .secondary()
        .build()
        .role(lumina::Role::Heading { level: 3 })
        .label(text)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn param_length_row(
    base_caption: &str,
    key: &str,
    num_state: &NumberInputState,
    min_a: f64,
    max_a: f64,
    step_a: f64,
    unit: crate::state::LengthUnit,
    on_commit_angstrom: impl Fn(f64) + 'static,
) -> View {
    let precision = match unit {
        crate::state::LengthUnit::Nanometers => 2,
        crate::state::LengthUnit::Angstroms => 1,
    };
    let field_label = format!("{base_caption} ({})", unit.suffix());
    hstack([
        label(&field_label)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(num_state)
            .key(key)
            .label(&field_label)
            .range(unit.from_angstrom_f32(min_a), unit.from_angstrom_f32(max_a))
            .step(unit.from_angstrom_f32(step_a))
            .precision(precision)
            .on_change(move |v| on_commit_angstrom(unit.to_angstrom_f64(v)))
            .build()
            .with_style(|s| s.width(crate::theme::scaled_px(96.0))),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

pub(super) fn param_number_row(
    caption: &str,
    key: &str,
    num_state: &NumberInputState,
    min: f32,
    max: f32,
    step: f32,
    on_commit: impl Fn(f32) + 'static,
) -> View {
    hstack([
        label(caption)
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        number_input(num_state)
            .key(key)
            .label(caption)
            .range(min, max)
            .step(step)
            .on_change(on_commit)
            .build()
            .with_style(|s| s.width(crate::theme::scaled_px(96.0))),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

pub(super) fn passivant_row(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    vstack([
        label("Surface passivation").caption().secondary().build(),
        select_with_state(PASSIVANT_OPTIONS, &ui.passivant_select)
            .label("Surface passivation")
            .on_change(clone!([state, ui], move |idx, _| {
                let species = idx_to_passivant(idx);
                let mut st = state.borrow_mut();
                match st.params {
                    PresetParams::SleeveBearing(ref mut p) => p.passivant = species,
                    PresetParams::TelescopingStrut(ref mut p) => p.passivant = species,
                    PresetParams::StewartArm(ref mut p) => p.passivant = species,
                    PresetParams::Diamond100Seed(ref mut p) => p.passivant = species,
                    PresetParams::PlanetaryReducer(ref mut p) => p.passivant = species,
                    PresetParams::StewartWorkstation(ref mut p) => p.passivant = species,
                    PresetParams::Pdk0Interlock(ref mut p) => p.passivant = species,
                    PresetParams::Pdk1Rotary(ref mut p) => p.passivant = species,
                    PresetParams::FlexureHinge(ref mut p) => p.passivant = species,
                    PresetParams::InvoluteGear(ref mut p) => p.passivant = species,
                    PresetParams::OrthogonalGears(ref mut p) => p.passivant = species,
                    PresetParams::ConcaveChannel(ref mut p) => p.passivant = species,
                    PresetParams::HeteroatomicBearing(_)
                    | PresetParams::ReactiveSubbox(_)
                    | PresetParams::MillionAtomBenchmark => {}
                }
                st.request_rebuild(false);
                drop(st);
                ui.bump_scene();
            }))
            .build()
            .fill_width(),
    ])
    .gap(Space::Xs)
    .build()
    .fill_width()
}

pub(super) fn dimer_toggle_row(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    hstack([
        label("Diamond (100) 2×1 dimers")
            .caption()
            .secondary()
            .build()
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        toggle(&ui.recon_toggle, "")
            .a11y_label("Diamond (100) 2×1 dimers")
            .on_change(clone!([state, ui], move |enabled| {
                let mut st = state.borrow_mut();
                match st.params {
                    PresetParams::SleeveBearing(ref mut p) => p.reconstruct_100_dimers = enabled,
                    PresetParams::ConcaveChannel(ref mut p) => p.reconstruct_100_dimers = enabled,
                    _ => {}
                }
                st.request_rebuild(false);
                drop(st);
                ui.bump_scene();
            }))
            .build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

pub(super) fn slice_row(
    key: &'static str,
    title: &'static str,
    sig: &lumina::Signal<f32>,
    on_change: impl Fn(f32) + 'static,
) -> View {
    let sig = sig.clone();
    let on_change = Rc::new(on_change);
    let slider_key = format!("{key}-slider");
    component(key, move || {
        with_control_size(ControlSize::Small, || {
            let pct = (sig.get() * 100.0).round() as i32;
            let cb = Rc::clone(&on_change);
            hstack([
                label(title)
                    .caption()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(62.0).flex_shrink(0.0)),
                slider(&sig)
                    .key(&slider_key)
                    .label(title)
                    .range(0.05, 1.0)
                    .on_change(move |v| cb(v))
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                label(format!("{pct}%"))
                    .caption()
                    .monospace()
                    .tabular_nums()
                    .secondary()
                    .build()
                    .with_style(|s| s.width(36.0)),
            ])
            .gap(Space::Sm)
            .align(AlignItems::Center)
            .build()
            .fill_width()
        })
    })
    .fill_width()
}

pub(super) fn kv_row(key: &str, value: String) -> View {
    hstack([
        label(key).caption().secondary().build(),
        spacer().build(),
        label(&value).caption().monospace().tabular_nums().build(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .build()
    .fill_width()
}

fn build_sculpt_motif_guide_card(ui: &WorkbenchUi) -> Vec<View> {
    let tc = ThemeContext::current_theme().colors().clone();
    let card = vstack([
        section_heading("SCULPT & MOTIF GRAFTING"),
        label(
            "Drag any atom in the 3D viewport to bend its 2-hop covalent neighborhood with live FIRE relaxation.",
        )
        .caption()
        .secondary()
        .wrap()
        .build(),
        label("Nanomechanics motif palette (8 motifs)")
            .caption()
            .tertiary()
            .build(),
        select_with_state(MOTIF_OPTIONS, &ui.motif_select)
            .label("Covalent grafting motif")
            .build()
            .fill_width(),
        label(
            "Click any surface atom or passivant to unlock Graft & Settle, Settle Local, Transmute, and Pin controls.",
        )
        .caption()
        .tertiary()
        .wrap()
        .build(),
    ])
    .gap(Space::Xs)
    .align(AlignItems::Stretch)
    .padding(Space::Sm)
    .build()
    .key("inspector-sculpt-guide-card")
    .with_style(move |s| {
        s.background(tc.surface_elevated)
            .border(1.0, tc.border)
            .corner_radius(lumina::Radius::Sm)
    })
    .fill_width();
    vec![card]
}

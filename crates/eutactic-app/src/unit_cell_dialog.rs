//! Arbitrary Unit-Cell & Custom CIF Crystal Motif Editor (`Model B` `dialog_shell` modal).
//!
//! Unifies the expanded 10-crystal built-in library (`Diamond`, `Silicon`, `3C-SiC`,
//! `Lonsdaleite`, `Germanium`, `Hexagonal BN`, `Graphite`, `2H-SiC`, `Alpha-Quartz`,
//! `Black Phosphorus`) with symmetry-expanded `.cif` imports and arbitrary `(a, b, c, α, β, γ)`
//! user-authored unit cells across `Box Fill (B)`, `Part Authoring`, and `.eutactic` bundles.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::RecipeMotif;
use eutactic_core::{Element, Hybridization, Motif, MotifSite, UnitCell, import_cif_motif};
use glam::DVec3;
use lumina::{AlignItems, Overflow, Radius, Role, Space, View, clone};
use lumina_ui::layout::{divider, hstack, label, spacer, vstack};
use lumina_ui::overlay::{Modal, Tooltip};
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    BadgeVariant, ButtonVariant, ControlSize, NumberInputState, SelectState, badge, button,
    dialog_shell, icon, interactive_surface, number_input, scroll_view, select_with_state,
    text_input, with_control_size,
};

use crate::icons;
use crate::platform_io;
use crate::state::{LengthUnit, WorkbenchState, WorkbenchUi};

/// Plain-language display names for the 10 built-in crystal motifs in dropdown order.
pub const BUILTIN_CRYSTAL_LABELS: &[&str] = &[
    "Cubic Diamond",
    "Silicon",
    "3C Silicon Carbide",
    "Lonsdaleite",
    "Germanium (Ge)",
    "Hexagonal BN (h-BN)",
    "Graphite (sp2 C)",
    "Wurtzite 2H-SiC",
    "Alpha-Quartz (SiO2)",
    "Black Phosphorus",
];

const SITE_ELEMENT_OPTIONS: &[&str] = &[
    "C", "H", "Si", "Ge", "N", "O", "F", "S", "P", "Al", "B", "Cl",
];

const SITE_HYB_OPTIONS: &[&str] = &["sp3", "sp2", "sp", "Term"];

/// Builds the combined dropdown label list: 10 built-in crystals followed by any saved custom / CIF motifs.
#[must_use]
pub fn crystal_motif_labels(custom_motifs: &[Motif]) -> Vec<String> {
    let mut out: Vec<String> = BUILTIN_CRYSTAL_LABELS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for m in custom_motifs {
        out.push(format!("{} (Custom)", m.name));
    }
    out
}

/// Maps a built-in crystal index (`0..BUILTIN_CRYSTAL_LABELS.len()`) to its materialized [`Motif`].
#[must_use]
pub fn builtin_crystal_motif(idx: usize) -> Motif {
    match idx {
        1 => Motif::silicon(),
        2 => Motif::sic_3c(),
        3 => Motif::lonsdaleite(),
        4 => Motif::germanium(),
        5 => Motif::hexagonal_bn(),
        6 => Motif::graphite(),
        7 => Motif::sic_2h(),
        8 => Motif::alpha_quartz(),
        9 => Motif::black_phosphorus(),
        _ => Motif::cubic_diamond(3.567),
    }
}

/// Maps a combined dropdown index (built-ins + `custom_motifs`) to a [`RecipeMotif`].
#[must_use]
pub fn crystal_recipe_motif_at(idx: usize, custom_motifs: &[Motif]) -> RecipeMotif {
    match idx {
        0 => RecipeMotif::CubicDiamond { a: None },
        1 => RecipeMotif::Silicon { a: None },
        2 => RecipeMotif::Sic3c { a: None },
        3 => RecipeMotif::Lonsdaleite,
        4 => RecipeMotif::Germanium { a: None },
        5 => RecipeMotif::HexagonalBn,
        6 => RecipeMotif::Graphite,
        7 => RecipeMotif::Sic2h,
        8 => RecipeMotif::AlphaQuartz,
        9 => RecipeMotif::BlackPhosphorus,
        other => {
            let custom_idx = other.saturating_sub(BUILTIN_CRYSTAL_LABELS.len());
            if let Some(m) = custom_motifs.get(custom_idx) {
                RecipeMotif::from_motif(m)
            } else {
                RecipeMotif::CubicDiamond { a: None }
            }
        }
    }
}

/// Finds the combined dropdown index corresponding to `motif` (built-in or saved custom motif).
#[must_use]
pub fn crystal_motif_index_for(motif: &RecipeMotif, custom_motifs: &[Motif]) -> usize {
    match motif {
        RecipeMotif::CubicDiamond { .. } => 0,
        RecipeMotif::Silicon { .. } => 1,
        RecipeMotif::Sic3c { .. } => 2,
        RecipeMotif::Lonsdaleite => 3,
        RecipeMotif::Germanium { .. } => 4,
        RecipeMotif::HexagonalBn => 5,
        RecipeMotif::Graphite => 6,
        RecipeMotif::Sic2h => 7,
        RecipeMotif::AlphaQuartz => 8,
        RecipeMotif::BlackPhosphorus => 9,
        RecipeMotif::Custom { name, .. } => custom_motifs
            .iter()
            .position(|m| m.name.eq_ignore_ascii_case(name))
            .map_or(0, |i| BUILTIN_CRYSTAL_LABELS.len() + i),
        RecipeMotif::Cif { name, .. } => name
            .as_deref()
            .and_then(|n| {
                custom_motifs
                    .iter()
                    .position(|m| m.name.eq_ignore_ascii_case(n))
            })
            .map_or(0, |i| BUILTIN_CRYSTAL_LABELS.len() + i),
    }
}

fn element_to_index(el: Element) -> usize {
    Element::ALL.iter().position(|&e| e == el).unwrap_or(0)
}

fn index_to_element(idx: usize) -> Element {
    Element::ALL.get(idx).copied().unwrap_or(Element::C)
}

fn hyb_to_index(h: Hybridization) -> usize {
    match h {
        Hybridization::Sp3 | Hybridization::Unassigned => 0,
        Hybridization::Sp2 => 1,
        Hybridization::Sp => 2,
        Hybridization::Terminal => 3,
    }
}

fn index_to_hyb(idx: usize) -> Hybridization {
    match idx {
        1 => Hybridization::Sp2,
        2 => Hybridization::Sp,
        3 => Hybridization::Terminal,
        _ => Hybridization::Sp3,
    }
}

/// Persistent widget state for one editable fractional basis site row in the Unit-Cell Editor.
pub struct UnitCellSiteRowState {
    /// Stable monotonic row ID for Lumina widget keying.
    pub id: u64,
    /// Element dropdown state.
    pub element: SelectState,
    /// Fractional coordinate `u` (`[0, 1)`).
    pub u: NumberInputState,
    /// Fractional coordinate `v` (`[0, 1)`).
    pub v: NumberInputState,
    /// Fractional coordinate `w` (`[0, 1)`).
    pub w: NumberInputState,
    /// Hybridization dropdown state.
    pub hyb: SelectState,
}

impl UnitCellSiteRowState {
    fn from_site(id: u64, site: MotifSite) -> Self {
        Self {
            id,
            element: SelectState::new(Some(element_to_index(site.element))),
            u: NumberInputState::new(site.frac.x as f32),
            v: NumberInputState::new(site.frac.y as f32),
            w: NumberInputState::new(site.frac.z as f32),
            hyb: SelectState::new(Some(hyb_to_index(site.hybridization))),
        }
    }

    fn to_site(&self) -> MotifSite {
        let el = index_to_element(self.element.selected_signal().get_untracked().unwrap_or(0));
        let u = f64::from(self.u.signal().get_untracked());
        let v = f64::from(self.v.signal().get_untracked());
        let w = f64::from(self.w.signal().get_untracked());
        let hyb = index_to_hyb(self.hyb.selected_signal().get_untracked().unwrap_or(0));
        MotifSite {
            element: el,
            frac: DVec3::new(u, v, w),
            hybridization: hyb,
        }
    }
}

/// Mutable Model-B draft owned by [`WorkbenchUiInner`] while the Unit-Cell & CIF Editor is open.
pub struct UnitCellEditorDraft {
    /// Monotonic counter for site row widget keys.
    pub next_row_id: u64,
    /// Editable fractional basis site rows.
    pub rows: Vec<UnitCellSiteRowState>,
    /// Optional provenance caption from the most recent `.cif` import (space group & expansion).
    pub cif_provenance: Option<String>,
}

impl Default for UnitCellEditorDraft {
    fn default() -> Self {
        let mut d = Self {
            next_row_id: 1,
            rows: Vec::new(),
            cif_provenance: None,
        };
        d.load_sites(&Motif::hexagonal_bn().sites);
        d
    }
}

impl UnitCellEditorDraft {
    /// Replaces all site rows from `sites`.
    pub fn load_sites(&mut self, sites: &[MotifSite]) {
        self.rows.clear();
        for &s in sites {
            let id = self.next_row_id;
            self.next_row_id = self.next_row_id.wrapping_add(1);
            self.rows.push(UnitCellSiteRowState::from_site(id, s));
        }
    }

    /// Appends a new fractional basis site row at `(0.0, 0.0, 0.0)`.
    pub fn push_site(&mut self, site: MotifSite) {
        let id = self.next_row_id;
        self.next_row_id = self.next_row_id.wrapping_add(1);
        self.rows.push(UnitCellSiteRowState::from_site(id, site));
    }
}

/// Loads `motif` into the Unit-Cell Editor's draft widgets (converting lengths into `unit`).
pub fn load_motif_into_editor(
    ui: &WorkbenchUi,
    motif: &Motif,
    unit: LengthUnit,
    provenance: Option<String>,
) {
    ui.unit_cell_name.set(&motif.name);
    ui.unit_cell_a.sync(unit.from_angstrom_f32(motif.cell.a));
    ui.unit_cell_b.sync(unit.from_angstrom_f32(motif.cell.b));
    ui.unit_cell_c.sync(unit.from_angstrom_f32(motif.cell.c));
    ui.unit_cell_alpha.sync(motif.cell.alpha_deg as f32);
    ui.unit_cell_beta.sync(motif.cell.beta_deg as f32);
    ui.unit_cell_gamma.sync(motif.cell.gamma_deg as f32);
    {
        let mut draft = ui.unit_cell_draft.borrow_mut();
        draft.load_sites(&motif.sites);
        draft.cif_provenance = provenance;
    }
    ui.unit_cell_rev
        .set(ui.unit_cell_rev.get_untracked().wrapping_add(1));
}

/// Reconstructs a candidate [`Motif`] from the Unit-Cell Editor's current draft widgets.
#[must_use]
pub fn read_motif_from_editor(ui: &WorkbenchUi, unit: LengthUnit) -> Motif {
    let raw_name = ui.unit_cell_name.get_untracked();
    let name = if raw_name.trim().is_empty() {
        "Custom Crystal".to_string()
    } else {
        raw_name.trim().to_string()
    };
    let cell = UnitCell {
        a: unit.to_angstrom_f64(ui.unit_cell_a.signal().get_untracked()),
        b: unit.to_angstrom_f64(ui.unit_cell_b.signal().get_untracked()),
        c: unit.to_angstrom_f64(ui.unit_cell_c.signal().get_untracked()),
        alpha_deg: f64::from(ui.unit_cell_alpha.signal().get_untracked()),
        beta_deg: f64::from(ui.unit_cell_beta.signal().get_untracked()),
        gamma_deg: f64::from(ui.unit_cell_gamma.signal().get_untracked()),
    };
    let sites = ui
        .unit_cell_draft
        .borrow()
        .rows
        .iter()
        .map(UnitCellSiteRowState::to_site)
        .collect();
    Motif { name, cell, sites }
}

/// Parses `.cif` text, loads the symmetry-expanded crystal into the Unit-Cell Editor draft, and
/// emits a plain-language summary toast.
pub fn import_cif_text_into_editor(
    ui: &WorkbenchUi,
    unit: LengthUnit,
    filename: &str,
    content: &str,
) -> Result<(), String> {
    let stem = std::path::Path::new(filename)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "CIF Crystal".to_string());
    let info = import_cif_motif(&stem, content).map_err(|e| e.to_string())?;
    let sg_suffix = info
        .space_group
        .as_deref()
        .map(|sg| format!(" · {sg}"))
        .unwrap_or_default();
    let prov = format!(
        "Imported from {filename}: {} asym -> {} cell sites ({} symops{sg_suffix})",
        info.asymmetric_sites,
        info.motif.sites.len(),
        info.symop_count
    );
    load_motif_into_editor(ui, &info.motif, unit, Some(prov.clone()));
    let _ = ui.toasts.success(prov);
    Ok(())
}

/// Saves the editor's current draft into `state.custom_motifs` and selects it in both `Box Fill`
/// and `Part Authoring`. Returns `Ok(saved_name)` or a plain-language validation error.
pub fn commit_unit_cell_editor(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Result<String, String> {
    let unit = state.borrow().length_unit;
    let motif = read_motif_from_editor(ui, unit);
    motif.validate()?;
    let saved_name = motif.name.clone();
    let recipe_motif = RecipeMotif::from_motif(&motif);
    let new_dropdown_idx = {
        let mut st = state.borrow_mut();
        let custom_pos = if let Some(pos) = st
            .custom_motifs
            .iter()
            .position(|m| m.name.eq_ignore_ascii_case(&saved_name))
        {
            st.custom_motifs[pos] = motif;
            pos
        } else {
            st.custom_motifs.push(motif);
            st.custom_motifs.len() - 1
        };
        st.authoring.shape_spec.motif = recipe_motif;
        BUILTIN_CRYSTAL_LABELS.len() + custom_pos
    };
    ui.shape_motif_select
        .selected_signal()
        .set(Some(new_dropdown_idx));
    ui.cad_motif_select
        .selected_signal()
        .set(Some(new_dropdown_idx));
    ui.unit_cell_open.set(false);
    ui.bump_scene();
    ui.bump_hud();
    Ok(saved_name)
}

/// Builds the **Custom Crystal & Unit-Cell Editor** modal when `ui.unit_cell_open` is `true`.
pub fn build_unit_cell_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.unit_cell_open.get() {
        return None;
    }

    let modal = Modal::new(&ui.unit_cell_open)
        .key("unit-cell-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(false)
        .on_cancel(clone!([ui], move || {
            ui.unit_cell_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_unit_cell_shell(&state, &ui)
        }))
        .build();

    Some(modal)
}

/// Builds the inner `dialog_shell` for the **Custom Crystal & Unit-Cell Editor** (exposed for headless tests).
pub fn build_unit_cell_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let _rev = ui.unit_cell_rev.get();
    let _scene = ui.scene_rev.get();
    let _a = ui.unit_cell_a.signal().get();
    let _b = ui.unit_cell_b.signal().get();
    let _c = ui.unit_cell_c.signal().get();
    let _al = ui.unit_cell_alpha.signal().get();
    let _be = ui.unit_cell_beta.signal().get();
    let _ga = ui.unit_cell_gamma.signal().get();
    let _name = ui.unit_cell_name.get();

    let tc = ThemeContext::current_theme().colors().clone();
    let (unit, saved_customs) = {
        let st = state.borrow();
        (st.length_unit, st.custom_motifs.clone())
    };
    let candidate = read_motif_from_editor(ui, unit);
    let validation = candidate.validate();
    let vol_a3 = candidate.cell.volume();
    let density_nm3 = candidate.atom_density_per_nm3();
    let formula = candidate.formula();
    let n_sites = candidate.sites.len();
    let provenance = ui.unit_cell_draft.borrow().cif_provenance.clone();

    let (len_min, len_max, len_step, len_prec) = match unit {
        LengthUnit::Nanometers => (0.05_f32, 20.0_f32, 0.01_f32, 3usize),
        LengthUnit::Angstroms => (0.5_f32, 200.0_f32, 0.1_f32, 2usize),
    };
    let unit_lbl = unit.suffix();

    let body = with_control_size(ControlSize::Small, || {
        // 1. Quick-start bar: Import .cif... or Load any built-in crystal preset
        let import_row = hstack([
            Tooltip::new(
                "Import a .cif crystal file with automatic space-group symmetry expansion and hybridization inference",
            )
            .trigger(
                button("Import .cif…")
                    .variant(ButtonVariant::Secondary)
                    .icon(icons::IMPORT)
                    .on_click(clone!([ui], move || {
                        let ui_cb = ui.clone();
                        platform_io::open_cif_file(move |res| match res {
                            Ok((fname, text)) => {
                                if let Err(err) =
                                    import_cif_text_into_editor(&ui_cb, unit, &fname, &text)
                                {
                                    let _ = ui_cb.toasts.error(err);
                                }
                            }
                            Err(err) => {
                                let _ = ui_cb.toasts.error(err);
                            }
                        });
                    }))
                    .build()
                    .key("unit-cell-import-cif-btn")
                    .no_shrink(),
            )
            .build(),
            select_with_state(BUILTIN_CRYSTAL_LABELS, &ui.unit_cell_template_select)
                .label("Starter crystal template")
                .build()
                .key("unit-cell-template-select")
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
            button("Load Preset")
                .variant(ButtonVariant::Ghost)
                .on_click(clone!([ui], move || {
                    let idx = ui
                        .unit_cell_template_select
                        .selected_signal()
                        .get_untracked()
                        .unwrap_or(0);
                    let m = builtin_crystal_motif(idx);
                    load_motif_into_editor(&ui, &m, unit, None);
                }))
                .build()
                .key("unit-cell-load-preset-btn")
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        // 2. Motif name + live crystallographic telemetry badges
        let name_row = hstack([
            label("Name").caption().secondary().build().no_shrink(),
            text_input(&ui.unit_cell_name)
                .label("Crystal motif name")
                .placeholder("e.g. Hexagonal BN or Custom Perovskite")
                .build()
                .key("unit-cell-name-input")
                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let telemetry_row = match &validation {
            Ok(()) => {
                let vol_txt = match unit {
                    LengthUnit::Nanometers => format!("{:.4} nm³", vol_a3 / 1_000.0),
                    LengthUnit::Angstroms => format!("{vol_a3:.1} Å³"),
                };
                hstack([
                    badge(if formula.is_empty() {
                        "No sites".to_string()
                    } else {
                        formula.clone()
                    })
                    .variant(BadgeVariant::Info)
                    .build()
                    .no_shrink(),
                    badge(format!("{n_sites} sites"))
                        .variant(BadgeVariant::Info)
                        .build()
                        .no_shrink(),
                    badge(vol_txt)
                        .variant(BadgeVariant::Info)
                        .build()
                        .no_shrink(),
                    badge(format!("{density_nm3:.1} atoms/nm³"))
                        .variant(BadgeVariant::Success)
                        .build()
                        .key("unit-cell-density-badge")
                        .no_shrink(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width()
            }
            Err(err) => hstack([badge(err.clone())
                .variant(BadgeVariant::Warning)
                .build()
                .key("unit-cell-validation-badge")])
            .align(AlignItems::Center)
            .build()
            .fill_width(),
        };

        // 3. Unit-cell parameters (a, b, c in active LengthUnit + α, β, γ in degrees)
        let lens_row = hstack([
            cell_num_field(
                &format!("a ({unit_lbl})"),
                "unit-cell-a",
                &ui.unit_cell_a,
                len_min,
                len_max,
                len_step,
                len_prec,
            ),
            cell_num_field(
                &format!("b ({unit_lbl})"),
                "unit-cell-b",
                &ui.unit_cell_b,
                len_min,
                len_max,
                len_step,
                len_prec,
            ),
            cell_num_field(
                &format!("c ({unit_lbl})"),
                "unit-cell-c",
                &ui.unit_cell_c,
                len_min,
                len_max,
                len_step,
                len_prec,
            ),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let angs_row = hstack([
            cell_num_field(
                "Alpha (°)",
                "unit-cell-alpha",
                &ui.unit_cell_alpha,
                15.0,
                165.0,
                1.0,
                1,
            ),
            cell_num_field(
                "Beta (°)",
                "unit-cell-beta",
                &ui.unit_cell_beta,
                15.0,
                165.0,
                1.0,
                1,
            ),
            cell_num_field(
                "Gamma (°)",
                "unit-cell-gamma",
                &ui.unit_cell_gamma,
                15.0,
                165.0,
                1.0,
                1,
            ),
        ])
        .gap(Space::Sm)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        // 4. Fractional Basis Sites table (scrollable)
        let sites_header = hstack([
            label(format!("FRACTIONAL BASIS SITES ({n_sites})"))
                .caption()
                .secondary()
                .build()
                .role(Role::Heading { level: 3 })
                .label("Fractional Basis Sites"),
            spacer().build(),
            button("Add Site")
                .variant(ButtonVariant::Ghost)
                .icon(icons::PLUS)
                .on_click(clone!([ui], move || {
                    ui.unit_cell_draft.borrow_mut().push_site(MotifSite {
                        element: Element::C,
                        frac: DVec3::ZERO,
                        hybridization: Hybridization::Sp3,
                    });
                    ui.unit_cell_rev
                        .set(ui.unit_cell_rev.get_untracked().wrapping_add(1));
                }))
                .build()
                .key("unit-cell-add-site-btn")
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width();

        let mut site_views: Vec<View> = Vec::new();
        {
            let draft = ui.unit_cell_draft.borrow();
            let can_delete = draft.rows.len() > 1;
            for (row_idx, row) in draft.rows.iter().enumerate() {
                let row_id = row.id;
                let row_view = hstack([
                    label(format!("#{}", row_idx + 1))
                        .caption()
                        .secondary()
                        .monospace()
                        .tabular_nums()
                        .build()
                        .with_style(|s| s.width(crate::theme::scaled_px(26.0)))
                        .no_shrink(),
                    select_with_state(SITE_ELEMENT_OPTIONS, &row.element)
                        .label(format!("Site {} element", row_idx + 1))
                        .on_change(clone!([ui], move |_, _| {
                            ui.unit_cell_rev
                                .set(ui.unit_cell_rev.get_untracked().wrapping_add(1));
                        }))
                        .build()
                        .key(format!("unit-cell-site-el-{row_id}"))
                        .with_style(|s| s.width(crate::theme::scaled_px(104.0)))
                        .no_shrink(),
                    number_input(&row.u)
                        .key(format!("unit-cell-site-u-{row_id}"))
                        .label(format!("Site {} u", row_idx + 1))
                        .range(-1.0, 2.0)
                        .step(0.05)
                        .precision(4)
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    number_input(&row.v)
                        .key(format!("unit-cell-site-v-{row_id}"))
                        .label(format!("Site {} v", row_idx + 1))
                        .range(-1.0, 2.0)
                        .step(0.05)
                        .precision(4)
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    number_input(&row.w)
                        .key(format!("unit-cell-site-w-{row_id}"))
                        .label(format!("Site {} w", row_idx + 1))
                        .range(-1.0, 2.0)
                        .step(0.05)
                        .precision(4)
                        .build()
                        .with_style(|s| s.flex(1.0).min_width(0.0)),
                    select_with_state(SITE_HYB_OPTIONS, &row.hyb)
                        .label(format!("Site {} hybridization", row_idx + 1))
                        .build()
                        .key(format!("unit-cell-site-hyb-{row_id}"))
                        .with_style(|s| s.width(crate::theme::scaled_px(104.0)))
                        .no_shrink(),
                    Tooltip::new("Remove basis site")
                        .trigger(
                            button("")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::TRASH)
                                .disabled(!can_delete)
                                .on_click(clone!([ui], move || {
                                    ui.unit_cell_draft
                                        .borrow_mut()
                                        .rows
                                        .retain(|r| r.id != row_id);
                                    ui.unit_cell_rev
                                        .set(ui.unit_cell_rev.get_untracked().wrapping_add(1));
                                }))
                                .build()
                                .key(format!("unit-cell-site-del-{row_id}"))
                                .no_shrink(),
                        )
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width();
                site_views.push(row_view);
            }
        }

        let sites_col_header = hstack([
            hstack([label("#").caption().secondary().monospace().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.width(crate::theme::scaled_px(26.0)))
                .no_shrink(),
            hstack([label("Element").caption().secondary().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.width(crate::theme::scaled_px(104.0)))
                .no_shrink(),
            hstack([label("u (frac)").caption().secondary().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            hstack([label("v (frac)").caption().secondary().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            hstack([label("w (frac)").caption().secondary().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.flex(1.0).min_width(0.0)),
            hstack([label("Bonding").caption().secondary().build()])
                .align(AlignItems::Center)
                .build()
                .with_style(|s| s.width(crate::theme::scaled_px(104.0)))
                .no_shrink(),
            View::new()
                .with_style(|s| s.width(crate::theme::scaled_px(27.0)))
                .no_shrink(),
        ])
        .gap(Space::Xs)
        .align(AlignItems::Center)
        .build()
        .fill_width()
        .no_shrink();

        let sites_list = vstack(site_views)
            .gap(Space::Xs)
            .align(AlignItems::Stretch)
            .build()
            .fill_width();
        let sites_scroll = scroll_view(sites_list)
            .controller(&ui.unit_cell_sites_scroll)
            .key_prefix("unit-cell-sites-scroll")
            .fill()
            .build();
        let sites_box = View::new()
            .key("unit-cell-sites-container")
            .with_style(move |s| {
                s.column()
                    .align(AlignItems::Stretch)
                    .gap(Space::Xs)
                    .width_percent(100.0)
                    .height(crate::theme::scaled_px(172.0))
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
                    .padding(Space::Sm)
                    .background(tc.surface_elevated)
                    .border(1.0, tc.border)
                    .corner_radius(Radius::Sm)
            })
            .child(sites_col_header)
            .child(sites_scroll);

        let mut sections: Vec<View> = vec![import_row, name_row, telemetry_row];
        if let Some(prov) = provenance {
            sections.push(
                label(prov)
                    .caption()
                    .secondary()
                    .wrap()
                    .build()
                    .key("unit-cell-cif-provenance"),
            );
        }
        sections.push(divider().build());
        sections.push(
            label("UNIT CELL LATTICE PARAMETERS")
                .caption()
                .secondary()
                .build(),
        );
        sections.push(lens_row);
        sections.push(angs_row);
        sections.push(divider().build());
        sections.push(sites_header);
        sections.push(sites_box);

        // 5. Saved custom motifs strip (if any exist in this workspace)
        if !saved_customs.is_empty() {
            sections.push(divider().build());
            sections.push(
                label(format!("SAVED CUSTOM MOTIFS ({})", saved_customs.len()))
                    .caption()
                    .secondary()
                    .build(),
            );
            let mut saved_rows: Vec<View> = Vec::with_capacity(saved_customs.len());
            for m in saved_customs {
                let m_load = m.clone();
                let del_name = m.name.clone();
                let summary = format!(
                    "{} · {} · {:.1} atoms/nm³",
                    m.name,
                    m.formula(),
                    m.atom_density_per_nm3()
                );
                let row = hstack([
                    interactive_surface(
                        hstack([
                            icon(icons::BOX_SHAPE)
                                .size(crate::theme::scaled_px(13.0))
                                .color(tc.primary)
                                .build()
                                .no_shrink(),
                            label(summary)
                                .caption()
                                .monospace()
                                .tabular_nums()
                                .build()
                                .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                        ])
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .padding_edges(Space::Px(4.0), Space::Sm, Space::Px(4.0), Space::Sm)
                        .build()
                        .fill_width(),
                    )
                    .role(Role::Button)
                    .label(format!("Edit custom motif {}", m.name))
                    .on_click(clone!([ui, m_load], move || {
                        load_motif_into_editor(&ui, &m_load, unit, None);
                    }))
                    .build()
                    .with_style(move |s| {
                        s.flex_grow(1.0)
                            .min_width(0.0)
                            .background(tc.surface_elevated)
                            .border(1.0, tc.border)
                            .corner_radius(Radius::Sm)
                    }),
                    Tooltip::new(format!("Delete saved custom motif '{}'", m.name))
                        .trigger(
                            button("")
                                .variant(ButtonVariant::Ghost)
                                .icon(icons::TRASH)
                                .on_click(clone!([state, ui, del_name], move || {
                                    state
                                        .borrow_mut()
                                        .custom_motifs
                                        .retain(|x| !x.name.eq_ignore_ascii_case(&del_name));
                                    ui.shape_motif_select.selected_signal().set(Some(0));
                                    ui.cad_motif_select.selected_signal().set(Some(0));
                                    ui.bump_scene();
                                    ui.unit_cell_rev
                                        .set(ui.unit_cell_rev.get_untracked().wrapping_add(1));
                                }))
                                .build()
                                .no_shrink(),
                        )
                        .build(),
                ])
                .gap(Space::Xs)
                .align(AlignItems::Center)
                .build()
                .fill_width();
                saved_rows.push(row);
            }
            sections.push(
                vstack(saved_rows)
                    .gap(Space::Xs)
                    .align(AlignItems::Stretch)
                    .build()
                    .fill_width(),
            );
        }

        let content = vstack(sections)
            .gap(Space::Sm)
            .align(AlignItems::Stretch)
            .build()
            .fill_width();
        let scroller = scroll_view(content)
            .controller(&ui.unit_cell_body_scroll)
            .key_prefix("unit-cell-body-scroll")
            .fill()
            .build();
        View::new()
            .with_style(|s| {
                s.column()
                    .align(AlignItems::Stretch)
                    .width_percent(100.0)
                    .flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
            .child(scroller)
    });

    let (w, h) = crate::theme::clamped_dialog_size(660.0, 672.0, 920.0, 780.0);
    dialog_shell("Custom Crystal & Unit-Cell Editor", body)
        .subtitle("Import a .cif crystal or author arbitrary (a, b, c, α, β, γ) unit cells for Box Fill and Part Authoring")
        .size(w, h)
        .body_padding(Space::Lg)
        .confirm_label("Save Motif")
        .cancel_label("Cancel")
        .confirm_disabled(validation.is_err())
        .on_cancel(clone!([ui], move || {
            ui.unit_cell_open.set(false);
        }))
        .on_confirm(clone!([state, ui], move || {
            match commit_unit_cell_editor(&state, &ui) {
                Ok(name) => {
                    let _ = ui.toasts.success(format!(
                        "Saved custom crystal motif '{name}' — ready in Box Fill (B) and Part Authoring."
                    ));
                }
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
        }))
        .build()
        .key("unit-cell-dialog-shell")
}

fn cell_num_field(
    title: &str,
    key: &str,
    num_state: &NumberInputState,
    min: f32,
    max: f32,
    step: f32,
    precision: usize,
) -> View {
    vstack([
        label(title).caption().secondary().build(),
        number_input(num_state)
            .key(key)
            .label(title)
            .range(min, max)
            .step(step)
            .precision(precision)
            .build()
            .fill_width(),
    ])
    .gap(Space::Px(2.0))
    .align(AlignItems::Stretch)
    .build()
    .with_style(|s| s.flex(1.0).min_width(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_motif_catalog_maps_builtins_and_custom_round_trip() {
        let mut custom = Motif::hexagonal_bn();
        custom.name = "My h-BN".to_string();
        let customs = vec![custom.clone()];
        let labels = crystal_motif_labels(&customs);
        assert_eq!(labels.len(), BUILTIN_CRYSTAL_LABELS.len() + 1);
        assert_eq!(labels.last().map(String::as_str), Some("My h-BN (Custom)"));

        let rec_motif = crystal_recipe_motif_at(BUILTIN_CRYSTAL_LABELS.len(), &customs);
        assert_eq!(
            crystal_motif_index_for(&rec_motif, &customs),
            BUILTIN_CRYSTAL_LABELS.len()
        );
        let (resolved, _) = rec_motif.to_static_motif().expect("resolve custom");
        assert_eq!(resolved.sites.len(), 4);
        assert_eq!(resolved.formula(), "B2 N2");
    }
}

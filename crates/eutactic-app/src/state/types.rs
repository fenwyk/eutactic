//! Core state value types, unit formatters, and small pure helpers for `eutactic-app`.

use eutactic_cad::PresetKind;
use eutactic_phys::{LammpsExportOptions, LammpsPotential};
use serde::{Deserialize, Serialize};

/// Anchor / freeze state for a part in the 3D viewport and full-atomistic MD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartAnchorMode {
    /// Part is fully mobile.
    Free,
    /// Entire part (all atoms) is rigidly anchored (`AtomFlags::FROZEN`).
    AllAtoms,
    /// Carbon skeleton (`Element::C`) is locked while surface passivants (`H`/`F`/`Cl`) stay
    /// thermally mobile in full-atomistic MD.
    CarbonBackboneOnly,
}

/// Top-level studio workflow mode surfaced in the toolbar mode switcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WorkbenchMode {
    /// Parametric CAD authoring, Atomic DRC, DFM, PMF, Trajectory, Reactive Sub-Box, and Recipe Editor.
    #[default]
    Design,
    /// Interactive live reactive mechanosynthetic placement (`Build / Place`, M10).
    Place,
    /// Live 60 fps coupled BAOAB multibody machine co-simulator (`Machine Sim`, M11).
    Simulate,
    /// Layer-by-layer Atomic CAM & live-verified motif-cached additive nanofactory (`Factory`, M12).
    Factory,
}

impl WorkbenchMode {
    /// All workbench modes in toolbar order.
    pub const ALL: [Self; 4] = [Self::Design, Self::Place, Self::Simulate, Self::Factory];

    /// Stable widget key for layout tests and Lumina DevTools automation.
    #[cfg(test)]
    #[must_use]
    pub const fn widget_key(self) -> &'static str {
        match self {
            Self::Design => "workbench-mode-switcher-0",
            Self::Place => "workbench-mode-switcher-1",
            Self::Simulate => "workbench-mode-switcher-2",
            Self::Factory => "workbench-mode-switcher-3",
        }
    }

    /// Stable lowercase slug for `.eutactic` project bundle serialization.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Design => "design",
            Self::Place => "place",
            Self::Simulate => "simulate",
            Self::Factory => "factory",
        }
    }

    /// Parses a `.eutactic` project bundle mode slug into a [`WorkbenchMode`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Self {
        match slug {
            "place" => Self::Place,
            "simulate" => Self::Simulate,
            "factory" => Self::Factory,
            _ => Self::Design,
        }
    }
}

/// Display unit for lengths in inspector and status bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    /// Nanometers (`1 nm = 10 Å`).
    Nanometers,
    /// Ångströms (`1 Å = 0.1 nm`).
    Angstroms,
}

impl LengthUnit {
    /// Short unit suffix for tabular readouts.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Nanometers => "nm",
            Self::Angstroms => "Å",
        }
    }

    /// Scale factor multiplying an Ångström value to produce this display unit.
    #[must_use]
    pub const fn factor_from_angstrom(self) -> f64 {
        match self {
            Self::Nanometers => 0.1,
            Self::Angstroms => 1.0,
        }
    }

    /// Converts an Ångström value into a display-unit `f32` for numeric inputs.
    #[must_use]
    #[allow(clippy::wrong_self_convention)]
    pub fn from_angstrom_f32(self, val_a: f64) -> f32 {
        (val_a * self.factor_from_angstrom()) as f32
    }

    /// Converts a display-unit `f32` back into canonical Ångströms.
    #[must_use]
    pub fn to_angstrom_f64(self, display_val: f32) -> f64 {
        f64::from(display_val) / self.factor_from_angstrom()
    }

    /// Formats a length given in Ångströms into the active display unit.
    #[must_use]
    pub fn format_angstrom(self, val_a: f64) -> String {
        match self {
            Self::Nanometers => format!("{:.3} nm", val_a * 0.1),
            Self::Angstroms => format!("{:.2} Å", val_a),
        }
    }

    /// Formats a signed displacement given in Ångströms into the active display unit.
    #[must_use]
    pub fn format_signed_angstrom(self, val_a: f64) -> String {
        match self {
            Self::Nanometers => format!("{:+.3} nm", val_a * 0.1),
            Self::Angstroms => format!("{:+.2} Å", val_a),
        }
    }

    /// Formats a viewport physical vertical span (given in Ångströms) with adaptive precision
    /// in the active display unit (`nm` or `Å`) for compact status-bar readouts.
    #[must_use]
    pub fn format_view_span(self, span_a: f64) -> String {
        let (val, suffix) = match self {
            Self::Nanometers => (span_a.abs() * 0.1, "nm"),
            Self::Angstroms => (span_a.abs(), "Å"),
        };
        if val >= 100.0 {
            format!("{val:.0} {suffix}")
        } else if val >= 10.0 {
            format!("{val:.1} {suffix}")
        } else {
            format!("{val:.2} {suffix}")
        }
    }
}

/// Active interatomic force model driving interactive strain, FIRE relaxation, PMF, and steric calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForceModelKind {
    /// Classical UFF/MM3 covalent + shifted-force Lennard-Jones baseline (all supported elements).
    UffBaseline,
    /// UFF baseline plus the bundled two-scale AIREBO `C/H` Δ-NN residual (`0.01 meV` PMF RMSE).
    BundledAireboDelta,
    /// UFF baseline plus the bundled 9-element (`C, H, Si, Ge, N, O, F, S, Cl`) DFT-class Δ-NN residual
    /// (`orb-v3-conservative-inf-omat` + PBE-D3(BJ), compact `280.7 KB` `.edelta` pack).
    BundledDftHeteroDelta,
    /// UFF baseline plus a user-loaded two-scale Δ-NN `.edelta` or `.json` weight pack.
    CustomDelta,
}

impl ForceModelKind {
    /// Converts a dropdown selector index into a [`ForceModelKind`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::BundledAireboDelta,
            2 => Self::BundledDftHeteroDelta,
            3 => Self::CustomDelta,
            _ => Self::UffBaseline,
        }
    }

    /// Dropdown selector index corresponding to this force model.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::UffBaseline => 0,
            Self::BundledAireboDelta => 1,
            Self::BundledDftHeteroDelta => 2,
            Self::CustomDelta => 3,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::UffBaseline => "UFF Baseline",
            Self::BundledAireboDelta => "Two-Scale Δ-NN (AIREBO C/H)",
            Self::BundledDftHeteroDelta => "Two-Scale Δ-NN (DFT 9-Elem)",
            Self::CustomDelta => "Custom Δ-NN Weights",
        }
    }

    /// Stable internal cache-key tag for non-custom force models.
    #[must_use]
    pub const fn cache_key(self) -> &'static str {
        match self {
            Self::UffBaseline => "uff_baseline",
            Self::BundledAireboDelta => "bundled_airebo_delta",
            Self::BundledDftHeteroDelta => "bundled_dft_hetero_delta",
            Self::CustomDelta => "custom_delta",
        }
    }
}

/// Snapshot stored on Export dialog open so Cancel / Escape cleanly reverts previewed edits.
#[derive(Debug, Clone, Copy)]
pub struct ExportDraft {
    /// Selected potential index (`0` = AIREBO, `1` = AIREBO-M, `2` = Tersoff, `3` = Bonded Molecular, `4` = ReaxFF, `5` = MLIP / MACE-MP).
    pub potential_idx: usize,
    /// Equilibration temperature in Kelvin.
    pub temperature_k: f32,
    /// NVT/NVE step count.
    pub steps: f32,
    /// Emit per-part named LAMMPS groups, COM/force computes & mate drive blocks.
    pub include_part_groups: bool,
    /// Driven mate actuation steps (`0` = commented ready-to-enable drive block).
    pub actuation_steps: f32,
    /// Rotation period (picoseconds per full revolution) for driven revolute/helical mates (`1000.0` = `1 GHz`).
    pub actuation_period_ps: f32,
    /// Also emit a binary CHARMM/NAMD `.dcd` trajectory dump alongside `dump.lammpstrj`.
    pub dump_dcd: bool,
}

impl Default for ExportDraft {
    fn default() -> Self {
        Self {
            potential_idx: 3,
            temperature_k: 300.0,
            steps: 2_000.0,
            include_part_groups: true,
            actuation_steps: 0.0,
            actuation_period_ps: 50.0,
            dump_dcd: false,
        }
    }
}

impl ExportDraft {
    /// Converts the UI draft into [`LammpsExportOptions`].
    #[must_use]
    pub fn to_options(self) -> LammpsExportOptions {
        let potential = match self.potential_idx {
            1 => LammpsPotential::AireboMorse,
            2 => LammpsPotential::Tersoff,
            3 => LammpsPotential::BondedMolecular,
            4 => LammpsPotential::Reaxff,
            5 => LammpsPotential::MlipMace,
            _ => LammpsPotential::Airebo,
        };
        let steps = (self.steps.max(0.0).round()) as usize;
        let actuation_steps = (self.actuation_steps.max(0.0).round()) as usize;
        LammpsExportOptions {
            potential,
            temperature_k: f64::from(self.temperature_k.clamp(1.0, 5_000.0)),
            nvt_steps: steps,
            nve_steps: steps,
            include_part_groups: self.include_part_groups,
            actuation_steps,
            actuation_period_ps: f64::from(self.actuation_period_ps.clamp(1.0, 100_000.0)),
            dump_dcd: self.dump_dcd,
            ..LammpsExportOptions::default()
        }
    }
}

/// Authoritative classification of what backs the active assembly in [`WorkbenchState`].
///
/// Every authoring mutator, simulation builder, and export path dispatches on this enum
/// rather than probing `active_recipe.is_none()` and silently falling back to `self.params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentSourceKind {
    /// A built-in preset (either recipe-exact or procedural showcase).
    Preset(PresetKind),
    /// An explicit declarative `.eutactic.toml` [`AssemblyRecipe`].
    Recipe,
    /// An imported external structure (`.pdb`, `.mmp`, `.mol2`, `.xyz`, LAMMPS `.data`)
    /// or standalone `.eutactic` assembly snapshot.
    ImportedStandalone,
}

/// Converts a [`eutactic_core::Passivant`] into its selector index.
#[must_use]
pub const fn passivant_to_idx(p: eutactic_core::Passivant) -> usize {
    match p {
        eutactic_core::Passivant::Hydrogen => 0,
        eutactic_core::Passivant::Fluorine => 1,
        eutactic_core::Passivant::Chlorine => 2,
        eutactic_core::Passivant::BareActiveSite => 3,
    }
}

/// Converts a selector index back into a [`eutactic_core::Passivant`].
#[must_use]
pub const fn idx_to_passivant(idx: usize) -> eutactic_core::Passivant {
    match idx {
        1 => eutactic_core::Passivant::Fluorine,
        2 => eutactic_core::Passivant::Chlorine,
        3 => eutactic_core::Passivant::BareActiveSite,
        _ => eutactic_core::Passivant::Hydrogen,
    }
}

/// Deterministic FNV-1a 64-bit content fingerprint `(len, hash)` for atomic-save reload detection.
#[must_use]
pub fn recipe_fingerprint(text: &str) -> (u64, u64) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in text.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (text.len() as u64, hash)
}

/// Plain-language helper formatting an atom count with thousands separators.
#[must_use]
pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

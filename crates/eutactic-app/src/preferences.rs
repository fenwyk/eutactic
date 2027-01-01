//! Persistent user preferences for `eutactic-app`.
//!
//! On desktop targets, preferences are stored as JSON in the platform's standard
//! application configuration directory (for example
//! `~/Library/Application Support/eutactic/preferences.json` on macOS,
//! `$XDG_CONFIG_HOME/eutactic/preferences.json` on Linux, or
//! `%APPDATA%\eutactic\preferences.json` on Windows). On `wasm32`, preferences
//! live in memory for the current session.

#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::renderer::RenderStyle;
use crate::state::{ForceModelKind, LengthUnit};

/// Maximum viewport frame rate on native desktop (prevents unbounded Mailbox GPU spin).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameRateLimit {
    /// Lock presentation to the display's hardware VSync refresh rate (`PresentationMode::Vsync`).
    Vsync,
    /// Power-saving 30 fps ceiling.
    Fps30,
    /// Standard 60 fps ceiling.
    Fps60,
    /// High-refresh 120 fps ceiling.
    Fps120,
    /// High-refresh 144 fps ceiling.
    Fps144,
    /// Default ultra-smooth 240 fps ceiling (bounds Vulkan/Wayland Mailbox loops).
    #[default]
    Fps240,
    /// Uncapped Mailbox presentation (benchmarking only; may saturate GPU).
    Unlimited,
}

impl FrameRateLimit {
    /// Dropdown selector labels in index order.
    pub const LABELS: &[&str] = &[
        "VSync (Display)",
        "30 fps (Power Saver)",
        "60 fps",
        "120 fps",
        "144 fps",
        "240 fps (Default)",
        "Unlimited",
    ];

    /// Converts a dropdown index into a [`FrameRateLimit`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Vsync,
            1 => Self::Fps30,
            2 => Self::Fps60,
            3 => Self::Fps120,
            4 => Self::Fps144,
            6 => Self::Unlimited,
            _ => Self::Fps240,
        }
    }

    /// Dropdown index corresponding to this limit.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Vsync => 0,
            Self::Fps30 => 1,
            Self::Fps60 => 2,
            Self::Fps120 => 3,
            Self::Fps144 => 4,
            Self::Fps240 => 5,
            Self::Unlimited => 6,
        }
    }

    /// Plain-language display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Vsync => "VSync (Display)",
            Self::Fps30 => "30 fps",
            Self::Fps60 => "60 fps",
            Self::Fps120 => "120 fps",
            Self::Fps144 => "144 fps",
            Self::Fps240 => "240 fps",
            Self::Unlimited => "Unlimited",
        }
    }

    /// Returns the numeric FPS cap (`None` for `Unlimited`, or detected display Hz for `Vsync`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn fps_cap(self, display_refresh_hz: Option<f64>) -> Option<f64> {
        match self {
            Self::Vsync => Some(display_refresh_hz.unwrap_or(60.0).clamp(30.0, 480.0)),
            Self::Fps30 => Some(30.0),
            Self::Fps60 => Some(60.0),
            Self::Fps120 => Some(120.0),
            Self::Fps144 => Some(144.0),
            Self::Fps240 => Some(240.0),
            Self::Unlimited => None,
        }
    }

    /// Minimum frame interval enforced by the native software pacer.
    ///
    /// Returns `None` for `Unlimited`, and also returns `None` for `Vsync` when hardware
    /// `PresentationMode::Vsync` (`Fifo`) is already active on the swapchain.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn min_frame_interval(
        self,
        display_refresh_hz: Option<f64>,
        hw_vsync_active: bool,
    ) -> Option<Duration> {
        match self {
            Self::Unlimited => None,
            Self::Vsync if hw_vsync_active => None,
            _ => self
                .fps_cap(display_refresh_hz)
                .map(|hz| Duration::from_secs_f64(1.0 / hz)),
        }
    }

    /// Parses a CLI `--max-fps` argument (`"vsync"`, `"unlimited"`, `"0"`, or integer `10..=1000`).
    ///
    /// Returns `(Some(preset), None)` for exact presets, or `(None, Some(custom_fps))` for a custom
    /// numeric cap.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn parse_cli_spec(raw: &str) -> Option<(Option<Self>, Option<u16>)> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "vsync" | "display" | "fifo" => Some((Some(Self::Vsync), None)),
            "unlimited" | "uncapped" | "off" | "none" | "0" => Some((Some(Self::Unlimited), None)),
            "30" => Some((Some(Self::Fps30), None)),
            "60" => Some((Some(Self::Fps60), None)),
            "120" => Some((Some(Self::Fps120), None)),
            "144" => Some((Some(Self::Fps144), None)),
            "240" => Some((Some(Self::Fps240), None)),
            _ => s
                .parse::<u16>()
                .ok()
                .map(|n| (None, Some(n.clamp(10, 1000)))),
        }
    }
}

/// Workspace complexity profile persisted in [`UserPreferences`].
///
/// Both profiles operate on the exact same `Assembly` / `AssemblyRecipe` / `.eutactic` project
/// bundle so switching between `Simple` (Beginner) and `Full` (Engineering) never loses edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceProfile {
    /// Complete engineering workbench (Design / Place / Simulate / Factory, DRC, DFM, PMF, Recipes, LAMMPS).
    #[default]
    Full,
    /// Streamlined beginner-friendly sandbox emphasizing freehand atom/bond drawing, 3D Box/Shape Fill,
    /// live sculpting, relaxation, and 300 K thermal simulation without advanced panel clutter.
    Simple,
}

impl WorkspaceProfile {
    /// Converts a dropdown index into a [`WorkspaceProfile`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Simple,
            _ => Self::Full,
        }
    }

    /// Dropdown index corresponding to this profile.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Full => 0,
            Self::Simple => 1,
        }
    }

    /// Returns `true` when the streamlined beginner profile is active.
    #[must_use]
    pub const fn is_simple(self) -> bool {
        matches!(self, Self::Simple)
    }
}

/// Visibility behavior for the 3D kinematic mate axis gizmo overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MateGizmoMode {
    /// Never draw the 3D kinematic mate axis gizmo.
    Off,
    /// Show the 3D mate axis gizmo automatically while scrubbing or switching a mate,
    /// then hide it once idle so resting inspection stays clean.
    #[default]
    WhileScrubbing,
    /// Keep the 3D mate axis gizmo pinned on continuously.
    Always,
}

impl MateGizmoMode {
    /// Converts a dropdown index into a [`MateGizmoMode`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Off,
            2 => Self::Always,
            _ => Self::WhileScrubbing,
        }
    }

    /// Dropdown index corresponding to this mode.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::WhileScrubbing => 1,
            Self::Always => 2,
        }
    }
}

/// Selected UI theme family persisted in user preferences.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    /// Unified Lattice optical-bench theme (Light, Dark, and High Contrast).
    #[default]
    Lattice,
    /// One of `lumina-ui`'s built-in theme families or canonical theme slugs.
    Builtin(String),
    /// External `.theme.toml` or `.theme.json` file loaded from disk.
    CustomFile(String),
}

impl ThemeChoice {
    /// Built-in theme families offered in the Preferences Theme dropdown:
    /// `(canonical_id, display_label, supports_dark_mode)`.
    pub const BUILTIN_PRESETS: &'static [(&'static str, &'static str, bool)] = &[
        ("frosted_obsidian", "Frosted & Obsidian", true),
        ("glass", "Measured Glass", true),
        ("win11", "Windows 11", true),
        ("breeze", "Breeze", true),
        ("adwaita", "Adwaita", true),
        ("high_contrast", "High Contrast", true),
        ("ember", "Ember", false),
        ("solstice", "Solstice", false),
        ("aqua", "Aqua", false),
        ("aqua_graphite", "Aqua Graphite", false),
        ("vista", "Vista", false),
        ("default", "Lumina Default", false),
    ];

    /// Dropdown labels in exact index order (index `0` = Lattice, last = Custom Theme File).
    pub const SELECTOR_LABELS: &'static [&'static str] = &[
        "Lattice (Default)",
        "Frosted & Obsidian",
        "Measured Glass",
        "Windows 11",
        "Breeze",
        "Adwaita",
        "High Contrast",
        "Ember",
        "Solstice",
        "Aqua",
        "Aqua Graphite",
        "Vista",
        "Lumina Default",
        "Custom Theme File",
    ];

    /// Dropdown index corresponding to [`ThemeChoice::CustomFile`].
    pub const CUSTOM_FILE_INDEX: usize = Self::BUILTIN_PRESETS.len() + 1;

    /// Returns `true` when this theme family provides paired light and dark variants.
    #[must_use]
    pub fn supports_dark_mode(&self) -> bool {
        match self {
            Self::Lattice => true,
            Self::Builtin(id) => {
                let norm = id.trim().to_ascii_lowercase();
                matches!(
                    norm.as_str(),
                    "frosted_obsidian" | "glass" | "win11" | "breeze" | "adwaita" | "high_contrast"
                )
            }
            Self::CustomFile(_) => false,
        }
    }

    /// Returns the dropdown index corresponding to this choice.
    #[must_use]
    pub fn to_index(&self) -> usize {
        match self {
            Self::Lattice => 0,
            Self::Builtin(id) => Self::BUILTIN_PRESETS
                .iter()
                .position(|&(slug, _, _)| slug.eq_ignore_ascii_case(id.trim()))
                .map_or(0, |i| i + 1),
            Self::CustomFile(_) => Self::CUSTOM_FILE_INDEX,
        }
    }

    /// Reconstructs a [`ThemeChoice`] from a dropdown index and custom file path.
    #[must_use]
    pub fn from_index(idx: usize, custom_path: &str) -> Self {
        if idx == 0 {
            Self::Lattice
        } else if idx == Self::CUSTOM_FILE_INDEX {
            Self::CustomFile(custom_path.trim().to_owned())
        } else if let Some(&(slug, _, _)) = Self::BUILTIN_PRESETS.get(idx - 1) {
            Self::Builtin(slug.to_owned())
        } else {
            Self::Lattice
        }
    }

    /// Returns the custom theme file path when [`Self::CustomFile`] is active.
    #[must_use]
    pub fn custom_file_path(&self) -> Option<&str> {
        match self {
            Self::CustomFile(path) => Some(path.as_str()),
            _ => None,
        }
    }
}

/// UI magnification preset persisted in [`UserPreferences`].
///
/// Mirrors Lumina Builder's 4-tier magnification ladder (`Compact`, `Default`,
/// `Large`, `Extra Large`) across Lattice, built-in `lumina-ui` themes, and
/// custom TOML/JSON themes so icon-only segmented controls, toolbars, and
/// inspectors remain crisp at any viewing distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SizePreset {
    /// 12 px body — dense CAD workbench default (`100%`).
    #[default]
    Compact,
    /// 14 px body — comfortable desktop scale (`117%`).
    Default,
    /// 16 px body — larger icons and controls for comfortable distance viewing (`133%`).
    Large,
    /// 18 px body — maximum legibility and high accessibility (`150%`).
    ExtraLarge,
}

impl SizePreset {
    /// All magnification presets in ascending size order.
    pub const ALL: [Self; 4] = [Self::Compact, Self::Default, Self::Large, Self::ExtraLarge];

    /// Dropdown selector labels in index order.
    pub const LABELS: &[&str] = &[
        "Compact (100%)",
        "Default (117%)",
        "Large (133%)",
        "Extra Large (150%)",
    ];

    /// Converts a dropdown index into a [`SizePreset`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Default,
            2 => Self::Large,
            3 => Self::ExtraLarge,
            _ => Self::Compact,
        }
    }

    /// Dropdown index corresponding to this preset.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Compact => 0,
            Self::Default => 1,
            Self::Large => 2,
            Self::ExtraLarge => 3,
        }
    }

    /// Next larger preset (saturates at [`Self::ExtraLarge`]).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Compact => Self::Default,
            Self::Default => Self::Large,
            Self::Large | Self::ExtraLarge => Self::ExtraLarge,
        }
    }

    /// Next smaller preset (saturates at [`Self::Compact`]).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Compact | Self::Default => Self::Compact,
            Self::Large => Self::Default,
            Self::ExtraLarge => Self::Large,
        }
    }

    /// Cycles to the next larger preset, wrapping from [`Self::ExtraLarge`] back to [`Self::Compact`].
    #[must_use]
    pub const fn cycle(self) -> Self {
        match self {
            Self::Compact => Self::Default,
            Self::Default => Self::Large,
            Self::Large => Self::ExtraLarge,
            Self::ExtraLarge => Self::Compact,
        }
    }

    /// Plain-language display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Compact => "Compact",
            Self::Default => "Default",
            Self::Large => "Large",
            Self::ExtraLarge => "Extra Large",
        }
    }

    /// Magnification percentage relative to the `12 px` compact CAD baseline.
    #[must_use]
    pub const fn percent(self) -> u16 {
        match self {
            Self::Compact => 100,
            Self::Default => 117,
            Self::Large => 133,
            Self::ExtraLarge => 150,
        }
    }

    /// Scale multiplier applied to [`crate::theme::LatticeTheme`] typography (whose authored
    /// baseline is `12 px` body at `Compact`, stepping `12 / 14 / 16 / 18 px`).
    #[must_use]
    pub const fn lattice_scale(self) -> f32 {
        match self {
            Self::Compact => 1.0,
            Self::Default => 14.0 / 12.0,
            Self::Large => 16.0 / 12.0,
            Self::ExtraLarge => 18.0 / 12.0,
        }
    }

    /// Chrome density multiplier applied to [`crate::theme::LatticeTheme`] control padding and
    /// row heights so controls grow cleanly with `12 / 14 / 16 / 18 px` text without
    /// super-linear toolbar or inspector bloat.
    #[must_use]
    pub const fn lattice_density_scale(self) -> f32 {
        match self {
            Self::Compact => 1.0,
            Self::Default => 1.10,
            Self::Large => 1.20,
            Self::ExtraLarge => 1.28,
        }
    }

    /// Scale multiplier applied to standard `14 px`-baseline `lumina-ui` built-in and custom
    /// [`lumina_ui::theme::ThemeConfig`] themes (matching Lumina Builder's `SizePreset::theme_scale`).
    #[must_use]
    pub const fn theme_config_scale(self) -> f32 {
        match self {
            Self::Compact => 12.0 / 14.0,
            Self::Default => 1.0,
            Self::Large => 16.0 / 14.0,
            Self::ExtraLarge => 18.0 / 14.0,
        }
    }

    /// Parses a CLI `--ui-size` argument (`compact`, `default`, `large`, `xl`, or `100`..`150`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn parse_cli_spec(raw: &str) -> Option<Self> {
        let norm = raw
            .trim()
            .trim_end_matches('%')
            .to_ascii_lowercase()
            .replace('-', "_");
        match norm.as_str() {
            "compact" | "small" | "100" => Some(Self::Compact),
            "default" | "standard" | "normal" | "medium" | "115" | "117" => Some(Self::Default),
            "large" | "lg" | "133" | "135" => Some(Self::Large),
            "extra_large" | "extralarge" | "xlarge" | "xl" | "150" => Some(Self::ExtraLarge),
            _ => None,
        }
    }
}

/// User-configurable workbench defaults persisted across sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPreferences {
    /// Selected UI theme family (Lattice, a `lumina-ui` built-in, or a custom theme file).
    pub theme: ThemeChoice,
    /// Optional custom accent color override as an uppercase `#RRGGBB` hex string (`None` = theme default).
    pub accent_color: Option<String>,
    /// Dark (`true`) vs. light (`false`) appearance for light/dark theme families.
    pub dark_mode: bool,
    /// Global UI magnification preset (`Compact` / `Default` / `Large` / `ExtraLarge`).
    pub ui_size: SizePreset,
    /// Preferred length unit (`nm` or `Å`).
    pub length_unit: LengthUnit,
    /// Default 3D molecular representation style.
    pub default_render_style: RenderStyle,
    /// Active 3D chemical element color palette (`Eutactic Studio`, `Jmol`, `MSEP`, `PubChem`, `Colorblind-Safe`).
    pub element_palette: eutactic_core::ElementPalette,
    /// Default interatomic force model (`CustomDelta` is never persisted as a default).
    pub default_force_model: ForceModelKind,
    /// Enable the compact equivariant neural FIRE warm-starter & preconditioner for relaxation
    /// and live sculpting (`false` runs plain standard FIRE).
    pub use_neural_fire_warmstart: bool,
    /// Default reactive backend for M5b Reactive Sub-Box, M10 Build/Place, and M12 Factory
    /// (`NeuralMechanosynth` runs offline C/H/Ge ZBL+ACE; choose `LammpsAirebo` or `MlipHttp` to opt out).
    pub default_reactive_backend: eutactic_phys::ReactiveBackendKind,
    /// 3D kinematic mate axis gizmo visibility policy.
    pub mate_gizmo_mode: MateGizmoMode,
    /// Whether the 3D cutaway plane boundary frame renders while a slice plane is active.
    pub show_cutaway_frame: bool,
    /// Whether surface passivant hydrogens are hidden by default.
    pub hide_hydrogens: bool,
    /// Whether cutaway planes slice only the housing part by default.
    pub cut_housing_only: bool,
    /// Workspace UI complexity profile (`Full` engineering workbench vs. `Simple` beginner sandbox).
    pub workspace_profile: WorkspaceProfile,
    /// Maximum interactive viewport frame rate (`240 fps` default to avoid unbounded Mailbox spin).
    pub frame_rate_limit: FrameRateLimit,
    /// Whether the compact WebGPU neural denoiser cleans path-traced stills, videos, and live GI
    /// (turn `false` for raw unbiased Monte Carlo output).
    pub pathtrace_denoiser: bool,
    /// Viewport ambient-occlusion shading mode (`Neural` = live GPU 64³ multi-scale cavity AO,
    /// `ClassicCpu` = legacy static CPU bake, `Off` = flat unoccluded).
    pub cavity_ao_mode: crate::cavity_ao::CavityAoMode,
    /// Partial atomic charge model (`Neural` = DFT-trained `EPOLR001`, `Gasteiger` = 1980
    /// topological fallback, `Off` = nonpolar zero charges).
    pub polar_charge_mode: eutactic_phys::PartialChargeMode,
    /// Enable the runtime pure-Rust Gaussian Process surrogate & Bayesian optimizer in Design
    /// Sweep (`0 KB` bundled weights; set `false` for uniform grid sweeps only).
    pub use_design_sweep_surrogate: bool,
    /// Advisory chemical yield & side-reaction risk predictor for Atomic DFM heatmaps and CAM
    /// build-order ranking (`Neural` = hybrid-DFT `EYIELD01`, `Off` = geometry-only DFM & raster CAM).
    pub chemical_yield_mode: eutactic_core::ChemicalYieldMode,
}

impl Default for UserPreferences {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::Lattice,
            accent_color: None,
            dark_mode: true,
            ui_size: SizePreset::Compact,
            length_unit: LengthUnit::Nanometers,
            default_render_style: RenderStyle::SpaceFilling,
            element_palette: eutactic_core::ElementPalette::default(),
            default_force_model: ForceModelKind::UffBaseline,
            use_neural_fire_warmstart: true,
            default_reactive_backend: eutactic_phys::ReactiveBackendKind::default_for_build(),
            mate_gizmo_mode: MateGizmoMode::WhileScrubbing,
            show_cutaway_frame: true,
            hide_hydrogens: false,
            cut_housing_only: false,
            workspace_profile: WorkspaceProfile::Full,
            frame_rate_limit: FrameRateLimit::Fps240,
            pathtrace_denoiser: cfg!(feature = "bundled-denoiser"),
            cavity_ao_mode: if cfg!(feature = "bundled-cavity-ao") {
                crate::cavity_ao::CavityAoMode::Neural
            } else {
                crate::cavity_ao::CavityAoMode::ClassicCpu
            },
            polar_charge_mode: eutactic_phys::PartialChargeMode::default(),
            use_design_sweep_surrogate: true,
            chemical_yield_mode: eutactic_core::ChemicalYieldMode::default_for_build(),
        }
    }
}

impl UserPreferences {
    /// Sanitizes any non-persistable variants and canonicalizes theme/accent values.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.theme = match self.theme {
            ThemeChoice::Lattice => ThemeChoice::Lattice,
            ThemeChoice::Builtin(slug) => {
                let trimmed = slug.trim();
                if trimmed.is_empty() {
                    ThemeChoice::Lattice
                } else {
                    ThemeChoice::Builtin(trimmed.to_owned())
                }
            }
            ThemeChoice::CustomFile(path) => ThemeChoice::CustomFile(path.trim().to_owned()),
        };
        self.accent_color = self
            .accent_color
            .as_deref()
            .and_then(crate::theme::parse_hex_color)
            .map(crate::theme::format_hex_color);
        if matches!(self.default_force_model, ForceModelKind::CustomDelta) {
            self.default_force_model = ForceModelKind::UffBaseline;
        }
        if matches!(
            self.default_reactive_backend,
            eutactic_phys::ReactiveBackendKind::ExportOnly
        ) {
            self.default_reactive_backend = eutactic_phys::ReactiveBackendKind::default_for_build();
        }
        self
    }

    /// Parses preferences JSON, falling back gracefully to defaults on malformed input.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_json_str(text: &str) -> Self {
        serde_json::from_str::<Self>(text)
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    /// Serializes preferences as pretty JSON.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.clone().sanitized())
    }

    /// Loads persisted preferences from disk (returns defaults if absent or unreadable).
    #[must_use]
    pub fn load() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = preferences_path()
                && let Ok(text) = std::fs::read_to_string(path)
            {
                return Self::from_json_str(&text);
            }
            Self::default()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::default()
        }
    }

    /// Persists preferences to disk (best-effort; returns a plain-language error on failure).
    pub fn save(&self) -> Result<(), String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(path) = preferences_path() else {
                return Err("Could not determine the user configuration directory.".to_string());
            };
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create preferences folder: {e}"))?;
            }
            let json = self
                .to_json_pretty()
                .map_err(|e| format!("Failed to serialize preferences: {e}"))?;
            std::fs::write(&path, json)
                .map_err(|e| format!("Failed to save preferences to '{}': {e}", path.display()))?;
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self;
            Ok(())
        }
    }

    /// Human-readable storage location hint for the Preferences dialog footer.
    #[must_use]
    pub fn storage_location_hint() -> String {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(path) = preferences_path() {
                if let Some(home) = std::env::var_os("HOME") {
                    let home_path = std::path::PathBuf::from(home);
                    if let Ok(rel) = path.strip_prefix(&home_path) {
                        return format!("~/{}", rel.display());
                    }
                }
                return path.display().to_string();
            }
            "Session only".to_string()
        }
        #[cfg(target_arch = "wasm32")]
        {
            "Session only in web browser".to_string()
        }
    }
}

/// Returns the platform-standard configuration directory for `eutactic`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn config_dir() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("eutactic")
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .map(|appdata| std::path::PathBuf::from(appdata).join("eutactic"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Some(std::path::PathBuf::from(xdg).join("eutactic"));
        }
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join(".config")
                .join("eutactic")
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn preferences_path() -> Option<std::path::PathBuf> {
    config_dir().map(|dir| dir.join("preferences.json"))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn preferences_round_trip_and_sanitize_custom_delta() {
        let prefs = UserPreferences {
            theme: ThemeChoice::Builtin("glass".to_owned()),
            accent_color: Some("#8b5cf6".to_owned()),
            dark_mode: false,
            ui_size: SizePreset::Large,
            length_unit: LengthUnit::Angstroms,
            default_render_style: RenderStyle::BallAndStick,
            element_palette: eutactic_core::ElementPalette::ColorblindSafe,
            default_force_model: ForceModelKind::CustomDelta,
            use_neural_fire_warmstart: false,
            default_reactive_backend: eutactic_phys::ReactiveBackendKind::LammpsAirebo,
            mate_gizmo_mode: MateGizmoMode::Always,
            show_cutaway_frame: false,
            hide_hydrogens: true,
            cut_housing_only: true,
            workspace_profile: WorkspaceProfile::Simple,
            frame_rate_limit: FrameRateLimit::Fps120,
            pathtrace_denoiser: false,
            cavity_ao_mode: crate::cavity_ao::CavityAoMode::ClassicCpu,
            polar_charge_mode: eutactic_phys::PartialChargeMode::Gasteiger,
            use_design_sweep_surrogate: false,
            chemical_yield_mode: eutactic_core::ChemicalYieldMode::Off,
        };
        let json = prefs.to_json_pretty().expect("serialize");
        let parsed = UserPreferences::from_json_str(&json);
        assert_eq!(parsed.theme, ThemeChoice::Builtin("glass".to_owned()));
        assert_eq!(parsed.accent_color.as_deref(), Some("#8B5CF6"));
        assert!(!parsed.dark_mode);
        assert_eq!(parsed.ui_size, SizePreset::Large);
        assert_eq!(parsed.length_unit, LengthUnit::Angstroms);
        assert_eq!(parsed.default_render_style, RenderStyle::BallAndStick);
        assert_eq!(
            parsed.element_palette,
            eutactic_core::ElementPalette::ColorblindSafe
        );
        assert_eq!(parsed.default_force_model, ForceModelKind::UffBaseline);
        assert!(!parsed.use_neural_fire_warmstart);
        assert_eq!(
            parsed.default_reactive_backend,
            eutactic_phys::ReactiveBackendKind::LammpsAirebo
        );
        assert_eq!(parsed.mate_gizmo_mode, MateGizmoMode::Always);
        assert!(!parsed.show_cutaway_frame);
        assert!(parsed.hide_hydrogens);
        assert!(parsed.cut_housing_only);
        assert_eq!(parsed.workspace_profile, WorkspaceProfile::Simple);
        assert_eq!(parsed.frame_rate_limit, FrameRateLimit::Fps120);
        assert_eq!(
            parsed.cavity_ao_mode,
            crate::cavity_ao::CavityAoMode::ClassicCpu
        );
        assert_eq!(
            parsed.polar_charge_mode,
            eutactic_phys::PartialChargeMode::Gasteiger
        );
        assert!(!parsed.use_design_sweep_surrogate);
        assert_eq!(
            parsed.chemical_yield_mode,
            eutactic_core::ChemicalYieldMode::Off
        );
    }

    #[test]
    fn size_preset_steps_indices_and_cli_parsing() {
        assert_eq!(SizePreset::default(), SizePreset::Compact);
        assert_eq!(SizePreset::Compact.prev(), SizePreset::Compact);
        assert_eq!(SizePreset::Compact.next(), SizePreset::Default);
        assert_eq!(SizePreset::Default.next(), SizePreset::Large);
        assert_eq!(SizePreset::Large.next(), SizePreset::ExtraLarge);
        assert_eq!(SizePreset::ExtraLarge.next(), SizePreset::ExtraLarge);
        assert_eq!(SizePreset::ExtraLarge.prev(), SizePreset::Large);
        assert_eq!(SizePreset::ExtraLarge.cycle(), SizePreset::Compact);
        for (idx, preset) in SizePreset::ALL.iter().copied().enumerate() {
            assert_eq!(preset.index(), idx);
            assert_eq!(SizePreset::from_index(idx), preset);
        }
        assert_eq!(
            SizePreset::parse_cli_spec("compact"),
            Some(SizePreset::Compact)
        );
        assert_eq!(
            SizePreset::parse_cli_spec("default"),
            Some(SizePreset::Default)
        );
        assert_eq!(SizePreset::parse_cli_spec("133%"), Some(SizePreset::Large));
        assert_eq!(
            SizePreset::parse_cli_spec("extra-large"),
            Some(SizePreset::ExtraLarge)
        );
        assert_eq!(
            SizePreset::parse_cli_spec("xl"),
            Some(SizePreset::ExtraLarge)
        );
        assert_eq!(SizePreset::parse_cli_spec("bogus"), None);
    }

    #[test]
    fn frame_rate_limit_defaults_indices_and_cli_parsing() {
        assert_eq!(FrameRateLimit::default(), FrameRateLimit::Fps240);
        for idx in 0..FrameRateLimit::LABELS.len() {
            let lim = FrameRateLimit::from_index(idx);
            assert_eq!(lim.index(), idx);
        }
        assert_eq!(
            FrameRateLimit::Fps240.min_frame_interval(None, false),
            Some(Duration::from_secs_f64(1.0 / 240.0))
        );
        assert_eq!(
            FrameRateLimit::Vsync.min_frame_interval(Some(144.0), true),
            None
        );
        assert_eq!(
            FrameRateLimit::Vsync.min_frame_interval(Some(144.0), false),
            Some(Duration::from_secs_f64(1.0 / 144.0))
        );
        assert_eq!(
            FrameRateLimit::Unlimited.min_frame_interval(Some(144.0), false),
            None
        );
        assert_eq!(
            FrameRateLimit::parse_cli_spec("vsync"),
            Some((Some(FrameRateLimit::Vsync), None))
        );
        assert_eq!(
            FrameRateLimit::parse_cli_spec("240"),
            Some((Some(FrameRateLimit::Fps240), None))
        );
        assert_eq!(
            FrameRateLimit::parse_cli_spec("165"),
            Some((None, Some(165)))
        );
        assert_eq!(
            FrameRateLimit::parse_cli_spec("0"),
            Some((Some(FrameRateLimit::Unlimited), None))
        );
        assert_eq!(FrameRateLimit::parse_cli_spec("bogus"), None);
    }

    #[test]
    fn preferences_missing_fields_and_invalid_json_use_defaults() {
        let partial =
            UserPreferences::from_json_str(r#"{"dark_mode": false, "accent_color": "invalid"}"#);
        assert_eq!(partial.theme, ThemeChoice::Lattice);
        assert!(partial.accent_color.is_none());
        assert!(!partial.dark_mode);
        assert_eq!(partial.mate_gizmo_mode, MateGizmoMode::WhileScrubbing);
        assert!(partial.show_cutaway_frame);

        let broken = UserPreferences::from_json_str("{not valid json");
        assert_eq!(broken, UserPreferences::default());
    }

    #[test]
    fn theme_choice_index_round_trips_all_entries() {
        for idx in 0..ThemeChoice::SELECTOR_LABELS.len() {
            let choice = ThemeChoice::from_index(idx, "/tmp/custom.theme.toml");
            assert_eq!(choice.to_index(), idx);
        }
        assert!(ThemeChoice::Lattice.supports_dark_mode());
        assert!(ThemeChoice::Builtin("win11".to_owned()).supports_dark_mode());
        assert!(!ThemeChoice::Builtin("ember".to_owned()).supports_dark_mode());
        assert!(!ThemeChoice::CustomFile("/tmp/a.toml".to_owned()).supports_dark_mode());
    }
}

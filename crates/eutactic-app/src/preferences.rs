//! Persistent user preferences for `eutactic-app`.
//!
//! On desktop targets, preferences are stored as JSON in the platform's standard
//! application configuration directory (for example
//! `~/Library/Application Support/eutactic/preferences.json` on macOS,
//! `$XDG_CONFIG_HOME/eutactic/preferences.json` on Linux, or
//! `%APPDATA%\eutactic\preferences.json` on Windows). On `wasm32`, preferences
//! live in memory for the current session.

use serde::{Deserialize, Serialize};

use crate::renderer::RenderStyle;
use crate::state::{ForceModelKind, LengthUnit};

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
    /// Dropdown selector labels in index order.
    pub const LABELS: &[&str] = &["Off", "While scrubbing", "Always on"];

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

    /// Plain-language display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::WhileScrubbing => "While scrubbing",
            Self::Always => "Always on",
        }
    }
}

/// User-configurable workbench defaults persisted across sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPreferences {
    /// Dark (`true`) vs. light (`false`) appearance.
    pub dark_mode: bool,
    /// Preferred length unit (`nm` or `Å`).
    pub length_unit: LengthUnit,
    /// Default 3D molecular representation style.
    pub default_render_style: RenderStyle,
    /// Default interatomic force model (`CustomDelta` is never persisted as a default).
    pub default_force_model: ForceModelKind,
    /// 3D kinematic mate axis gizmo visibility policy.
    pub mate_gizmo_mode: MateGizmoMode,
    /// Whether the 3D cutaway plane boundary frame renders while a slice plane is active.
    pub show_cutaway_frame: bool,
    /// Whether surface passivant hydrogens are hidden by default.
    pub hide_hydrogens: bool,
    /// Whether cutaway planes slice only the housing part by default.
    pub cut_housing_only: bool,
}

impl Default for UserPreferences {
    fn default() -> Self {
        Self {
            dark_mode: true,
            length_unit: LengthUnit::Nanometers,
            default_render_style: RenderStyle::SpaceFilling,
            default_force_model: ForceModelKind::UffBaseline,
            mate_gizmo_mode: MateGizmoMode::WhileScrubbing,
            show_cutaway_frame: true,
            hide_hydrogens: false,
            cut_housing_only: false,
        }
    }
}

impl UserPreferences {
    /// Sanitizes any non-persistable variants (such as an ephemeral custom weight file).
    #[must_use]
    pub const fn sanitized(mut self) -> Self {
        if matches!(self.default_force_model, ForceModelKind::CustomDelta) {
            self.default_force_model = ForceModelKind::UffBaseline;
        }
        self
    }

    /// Parses preferences JSON, falling back gracefully to defaults on malformed input.
    #[must_use]
    pub fn from_json_str(text: &str) -> Self {
        serde_json::from_str::<Self>(text)
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    /// Serializes preferences as pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.sanitized())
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

#[cfg(not(target_arch = "wasm32"))]
fn preferences_path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("eutactic")
                .join("preferences.json")
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA").map(|appdata| {
            std::path::PathBuf::from(appdata)
                .join("eutactic")
                .join("preferences.json")
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Some(
                std::path::PathBuf::from(xdg)
                    .join("eutactic")
                    .join("preferences.json"),
            );
        }
        std::env::var_os("HOME").map(|home| {
            std::path::PathBuf::from(home)
                .join(".config")
                .join("eutactic")
                .join("preferences.json")
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn preferences_round_trip_and_sanitize_custom_delta() {
        let prefs = UserPreferences {
            dark_mode: false,
            length_unit: LengthUnit::Angstroms,
            default_render_style: RenderStyle::BallAndStick,
            default_force_model: ForceModelKind::CustomDelta,
            mate_gizmo_mode: MateGizmoMode::Always,
            show_cutaway_frame: false,
            hide_hydrogens: true,
            cut_housing_only: true,
        };
        let json = prefs.to_json_pretty().expect("serialize");
        let parsed = UserPreferences::from_json_str(&json);
        assert!(!parsed.dark_mode);
        assert_eq!(parsed.length_unit, LengthUnit::Angstroms);
        assert_eq!(parsed.default_render_style, RenderStyle::BallAndStick);
        assert_eq!(parsed.default_force_model, ForceModelKind::UffBaseline);
        assert_eq!(parsed.mate_gizmo_mode, MateGizmoMode::Always);
        assert!(!parsed.show_cutaway_frame);
        assert!(parsed.hide_hydrogens);
        assert!(parsed.cut_housing_only);
    }

    #[test]
    fn preferences_missing_fields_and_invalid_json_use_defaults() {
        let partial = UserPreferences::from_json_str(r#"{"dark_mode": false}"#);
        assert!(!partial.dark_mode);
        assert_eq!(partial.mate_gizmo_mode, MateGizmoMode::WhileScrubbing);
        assert!(partial.show_cutaway_frame);

        let broken = UserPreferences::from_json_str("{not valid json");
        assert_eq!(broken, UserPreferences::default());
    }
}

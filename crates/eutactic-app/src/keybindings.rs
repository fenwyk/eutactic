//! User-remappable keyboard bindings, conflict validation, and persistence for `eutactic-app`.
//!
//! All workbench shortcuts are registered in a shared [`ActionRegistry`] backed by
//! stable dotted [`ActionId`]s. Only user overrides (bindings differing from factory
//! defaults) are persisted to `keybindings.json` next to `preferences.json` on desktop
//! targets, or to `localStorage` on `wasm32`. New actions added in future versions
//! automatically inherit their factory defaults without schema migration.

use std::collections::BTreeMap;

use lumina::{Key, Modifier, Modifiers, Shortcut};
use lumina_ui::{ActionBinding, ActionId, ActionRegistry, ActionSpec};
use serde::{Deserialize, Serialize};

// =============================================================================
// Stable Action IDs
// =============================================================================

/// Open the universal Command Palette (`⌘K` / `Ctrl+K`).
pub const VIEW_COMMAND_PALETTE: ActionId = ActionId("view.command_palette");
/// Fit the 3D viewport camera to the active assembly (`R`).
pub const VIEW_FIT_CAMERA: ActionId = ActionId("view.fit_camera");
/// Toggle the 3D Move Part transform gizmo (`W`).
pub const TOOL_MOVE: ActionId = ActionId("tool.move");
/// Toggle the 3D Rotate Part transform gizmo (`E`).
pub const TOOL_ROTATE: ActionId = ActionId("tool.rotate");
/// Toggle the 3D kinematic mate axis gizmo (`G`).
pub const VIEW_MATE_GIZMO: ActionId = ActionId("view.mate_gizmo");
/// Toggle 3D click-to-measure caliper mode (`C`).
pub const VIEW_CALIPER: ActionId = ActionId("view.caliper");
/// Toggle the bottom analysis / DRC drawer (`D`).
pub const VIEW_DRAWER: ActionId = ActionId("view.drawer");
/// Step global UI magnification up one preset (`⌘]` / `Ctrl+]`, alternate `⌘=` / `Ctrl+=`).
pub const VIEW_UI_SCALE_UP: ActionId = ActionId("view.ui_scale_up");
/// Step global UI magnification down one preset (`⌘[` / `Ctrl+[`, alternate `⌘-` / `Ctrl+-`).
pub const VIEW_UI_SCALE_DOWN: ActionId = ActionId("view.ui_scale_down");
/// Reset global UI magnification to Compact `100%` (`⌘0` / `Ctrl+0`).
pub const VIEW_UI_SCALE_RESET: ActionId = ActionId("view.ui_scale_reset");

/// Open the New Machine starter wizard (`⌘N` / `Ctrl+N`).
pub const FILE_NEW_MACHINE: ActionId = ActionId("file.new_machine");
/// Save the active `.eutactic` project bundle (`⌘S` / `Ctrl+S`).
pub const FILE_SAVE_PROJECT: ActionId = ActionId("file.save_project");
/// Save the active `.eutactic` project bundle under a new path (`⇧⌘S` / `Ctrl+Shift+S`).
pub const FILE_SAVE_PROJECT_AS: ActionId = ActionId("file.save_project_as");
/// Open a `.eutactic` project bundle (`⇧⌘O` / `Ctrl+Shift+O`).
pub const FILE_OPEN_PROJECT: ActionId = ActionId("file.open_project");
/// Open a declarative `.eutactic.toml` / `.eutactic.json` recipe (`⌘O` / `Ctrl+O`).
pub const FILE_OPEN_RECIPE: ActionId = ActionId("file.open_recipe");
/// Open the embedded live Recipe Editor drawer tab (`⇧⌘R` / `Ctrl+Shift+R`).
pub const FILE_RECIPE_EDITOR: ActionId = ActionId("file.recipe_editor");
/// Compile and load the recipe source inside the Recipe Editor (`⌘Enter` / `Ctrl+Enter`).
pub const RECIPE_BUILD: ActionId = ActionId("recipe.build");
/// Import an external atomic structure file (`⇧⌘I` / `Ctrl+Shift+I`).
pub const FILE_IMPORT: ActionId = ActionId("file.import");
/// Load an external molecular dynamics trajectory (`⇧⌘T` / `Ctrl+Shift+T`).
pub const FILE_LOAD_TRAJECTORY: ActionId = ActionId("file.load_trajectory");
/// Compare a relaxed LAMMPS / SAMSON structure against ideal CAD (`⇧⌘L` / `Ctrl+Shift+L`).
pub const FILE_COMPARE_RELAXED: ActionId = ActionId("file.compare_relaxed");
/// Export a one-click Engineering Review Package (`⇧⌘P` / `Ctrl+Shift+P`).
pub const FILE_REVIEW_PACKAGE: ActionId = ActionId("file.review_package");
/// Open the Export deck & topology modal (`⌘E` / `Ctrl+E`).
pub const FILE_EXPORT: ActionId = ActionId("file.export");
/// Open the Studio Still & Video Capture modal (`F9`).
pub const FILE_STUDIO_CAPTURE: ActionId = ActionId("file.studio_capture");
/// Open Preferences (`⌘,` / `Ctrl+,`).
pub const APP_PREFERENCES: ActionId = ActionId("app.preferences");
/// Open or close the Keyboard Shortcuts editor (`⌘/` / `Ctrl+/` or `?`).
pub const APP_KEYBOARD_SHORTCUTS: ActionId = ActionId("app.keyboard_shortcuts");

/// Toggle Freehand Atom & Bond Draw mode (`A`).
pub const TOOL_DRAW: ActionId = ActionId("tool.draw");
/// Toggle 3D Box / Shape Crystal Fill mode (`B`).
pub const TOOL_SHAPE_FILL: ActionId = ActionId("tool.shape_fill");
/// Commit the active 3D Box / Shape Crystal Fill (`Enter`).
pub const TOOL_COMMIT_SHAPE_FILL: ActionId = ActionId("tool.commit_shape_fill");
/// Toggle 2D drag box / marquee atom selection mode (`Q`).
pub const TOOL_BOX_SELECT: ActionId = ActionId("tool.box_select");
/// Open and focus the Composable Atom Selection Query bar (`⇧Q`).
pub const EDIT_SELECTION_QUERY: ActionId = ActionId("edit.selection_query");
/// Toggle 3D Live FIRE Atomic Sculpt mode (`S`).
pub const TOOL_SCULPT: ActionId = ActionId("tool.sculpt");
/// Undo last edit (`⌘Z` / `Ctrl+Z`, alternate `Z`).
pub const EDIT_UNDO: ActionId = ActionId("edit.undo");
/// Redo last undone edit (`⇧⌘Z` / `Ctrl+Shift+Z`, alternate `Y`).
pub const EDIT_REDO: ActionId = ActionId("edit.redo");
/// Cut selection (`⌘X` / `Ctrl+X`).
pub const EDIT_CUT: ActionId = ActionId("edit.cut");
/// Copy selection (`⌘C` / `Ctrl+C`).
pub const EDIT_COPY: ActionId = ActionId("edit.copy");
/// Paste clipboard contents (`⌘V` / `Ctrl+V`).
pub const EDIT_PASTE: ActionId = ActionId("edit.paste");
/// Select all (`⌘A` / `Ctrl+A`).
pub const EDIT_SELECT_ALL: ActionId = ActionId("edit.select_all");
/// Duplicate selected atom cluster (`⌘D` / `Ctrl+D`).
pub const EDIT_DUPLICATE_CLUSTER: ActionId = ActionId("edit.duplicate_cluster");
/// Erase hovered or selected atoms (`Backspace`, alternate `Delete`).
pub const EDIT_ERASE_ATOMS: ActionId = ActionId("edit.erase_atoms");
/// Dismiss active modal / overlay or clear selection (`Esc`, global).
pub const APP_DISMISS: ActionId = ActionId("app.dismiss");

/// Play or pause the active machine simulation, trajectory, or factory animation (`Space`).
pub const PHYSICS_PLAY_PAUSE: ActionId = ActionId("physics.play_pause");
/// Relax assembly geometry with GPU FIRE energy minimization (`F`).
pub const PHYSICS_RELAX: ActionId = ActionId("physics.relax");
/// Run 300 K room-temperature Langevin molecular dynamics (`M`).
pub const PHYSICS_THERMAL_MD: ActionId = ActionId("physics.thermal_md");

/// Category label for viewport and 3D gizmo shortcuts.
pub const CAT_VIEWPORT: &str = "Viewport & Gizmos";
/// Category label for file, export, and dialog shortcuts.
pub const CAT_FILES: &str = "Files & Dialogs";
/// Category label for freehand, box-fill, and direct editing shortcuts.
pub const CAT_EDITING: &str = "Authoring & Editing";
/// Category label for physics and simulation playback shortcuts.
pub const CAT_PHYSICS: &str = "Physics & Simulation";

/// Ordered list of every remappable action ID in display order.
pub const ALL_ACTION_IDS: &[ActionId] = &[
    // Viewport & Gizmos
    VIEW_COMMAND_PALETTE,
    VIEW_FIT_CAMERA,
    TOOL_MOVE,
    TOOL_ROTATE,
    VIEW_MATE_GIZMO,
    VIEW_CALIPER,
    VIEW_DRAWER,
    VIEW_UI_SCALE_UP,
    VIEW_UI_SCALE_DOWN,
    VIEW_UI_SCALE_RESET,
    // Files & Dialogs
    FILE_NEW_MACHINE,
    FILE_SAVE_PROJECT,
    FILE_SAVE_PROJECT_AS,
    FILE_OPEN_PROJECT,
    FILE_OPEN_RECIPE,
    FILE_RECIPE_EDITOR,
    RECIPE_BUILD,
    FILE_IMPORT,
    FILE_LOAD_TRAJECTORY,
    FILE_COMPARE_RELAXED,
    FILE_REVIEW_PACKAGE,
    FILE_EXPORT,
    FILE_STUDIO_CAPTURE,
    APP_PREFERENCES,
    APP_KEYBOARD_SHORTCUTS,
    // Authoring & Editing
    TOOL_DRAW,
    TOOL_SHAPE_FILL,
    TOOL_COMMIT_SHAPE_FILL,
    TOOL_BOX_SELECT,
    EDIT_SELECTION_QUERY,
    TOOL_SCULPT,
    EDIT_UNDO,
    EDIT_REDO,
    EDIT_CUT,
    EDIT_COPY,
    EDIT_PASTE,
    EDIT_SELECT_ALL,
    EDIT_DUPLICATE_CLUSTER,
    EDIT_ERASE_ATOMS,
    APP_DISMISS,
    // Physics & Simulation
    PHYSICS_PLAY_PAUSE,
    PHYSICS_RELAX,
    PHYSICS_THERMAL_MD,
];

/// Returns the factory [`ActionSpec`] for `id`.
#[must_use]
pub fn spec_for(id: ActionId) -> ActionSpec {
    match id.0 {
        // Viewport & Gizmos
        "view.command_palette" => ActionSpec::new(VIEW_COMMAND_PALETTE, "Open Command Palette")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::K)),
        "view.fit_camera" => ActionSpec::new(VIEW_FIT_CAMERA, "Fit camera to assembly")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::R)),
        "tool.move" => ActionSpec::new(TOOL_MOVE, "Toggle 3D move part gizmo")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::W)),
        "tool.rotate" => ActionSpec::new(TOOL_ROTATE, "Toggle 3D rotate part gizmo")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::E)),
        "view.mate_gizmo" => ActionSpec::new(VIEW_MATE_GIZMO, "Toggle mate axis gizmo")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::G)),
        "view.caliper" => ActionSpec::new(VIEW_CALIPER, "Toggle 3D caliper mode")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::C)),
        "view.drawer" => ActionSpec::new(VIEW_DRAWER, "Toggle analysis drawer")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::key_only(Key::D)),
        "view.ui_scale_up" => ActionSpec::new(VIEW_UI_SCALE_UP, "Increase UI size")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::BracketRight))
            .alternate_shortcut(Shortcut::new(Modifier::Primary, Key::Equal)),
        "view.ui_scale_down" => ActionSpec::new(VIEW_UI_SCALE_DOWN, "Decrease UI size")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::BracketLeft))
            .alternate_shortcut(Shortcut::new(Modifier::Primary, Key::Minus)),
        "view.ui_scale_reset" => ActionSpec::new(VIEW_UI_SCALE_RESET, "Reset UI size")
            .category(CAT_VIEWPORT)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::Num0)),

        // Files & Dialogs
        "file.new_machine" => ActionSpec::new(FILE_NEW_MACHINE, "New nanomechanical machine")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::N)),
        "file.save_project" => ActionSpec::new(FILE_SAVE_PROJECT, "Save project bundle")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::S)),
        "file.save_project_as" => ActionSpec::new(FILE_SAVE_PROJECT_AS, "Save project bundle as…")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::S,
            )),
        "file.open_project" => ActionSpec::new(FILE_OPEN_PROJECT, "Open project bundle")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::O,
            )),
        "file.open_recipe" => ActionSpec::new(FILE_OPEN_RECIPE, "Open assembly recipe")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::open()),
        "file.recipe_editor" => ActionSpec::new(FILE_RECIPE_EDITOR, "Open live recipe editor")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::R,
            )),
        "recipe.build" => ActionSpec::new(RECIPE_BUILD, "Build & load recipe (in editor)")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::Enter)),
        "file.import" => ActionSpec::new(FILE_IMPORT, "Import atomic structure")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::I,
            )),
        "file.load_trajectory" => ActionSpec::new(FILE_LOAD_TRAJECTORY, "Load trajectory")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::T,
            )),
        "file.compare_relaxed" => {
            ActionSpec::new(FILE_COMPARE_RELAXED, "Compare relaxed LAMMPS/SAMSON file")
                .category(CAT_FILES)
                .default_shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::L,
                ))
        }
        "file.review_package" => {
            ActionSpec::new(FILE_REVIEW_PACKAGE, "Export engineering review package")
                .category(CAT_FILES)
                .default_shortcut(Shortcut::with_modifiers(
                    [Modifier::Primary, Modifier::Shift],
                    Key::P,
                ))
        }
        "file.export" => ActionSpec::new(FILE_EXPORT, "Export deck or topology")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::E)),
        "file.studio_capture" => {
            ActionSpec::new(FILE_STUDIO_CAPTURE, "Studio still & video capture")
                .category(CAT_FILES)
                .default_shortcut(Shortcut::key_only(Key::F9))
        }
        "app.preferences" => ActionSpec::new(APP_PREFERENCES, "Open preferences")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::Comma)),
        "app.keyboard_shortcuts" => ActionSpec::new(APP_KEYBOARD_SHORTCUTS, "Keyboard shortcuts")
            .category(CAT_FILES)
            .default_shortcut(Shortcut::new(Modifier::Primary, Key::Slash))
            .alternate_shortcut(Shortcut::new(Modifier::Shift, Key::Slash)),

        // Authoring & Editing
        "tool.draw" => ActionSpec::new(TOOL_DRAW, "Freehand atom & bond draw")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::A)),
        "tool.shape_fill" => ActionSpec::new(TOOL_SHAPE_FILL, "3D box / shape crystal fill")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::B)),
        "tool.commit_shape_fill" => {
            ActionSpec::new(TOOL_COMMIT_SHAPE_FILL, "Commit active 3D shape fill")
                .category(CAT_EDITING)
                .default_shortcut(Shortcut::key_only(Key::Enter))
        }
        "tool.box_select" => ActionSpec::new(TOOL_BOX_SELECT, "2D drag box / marquee select")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::Q)),
        "edit.selection_query" => ActionSpec::new(EDIT_SELECTION_QUERY, "Atom selection query bar")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::new(Modifier::Shift, Key::Q)),
        "tool.sculpt" => ActionSpec::new(TOOL_SCULPT, "Live FIRE atomic sculpt")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::S)),
        "edit.undo" => ActionSpec::new(EDIT_UNDO, "Undo last edit")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::undo())
            .alternate_shortcut(Shortcut::key_only(Key::Z)),
        "edit.redo" => ActionSpec::new(EDIT_REDO, "Redo last edit")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::redo())
            .alternate_shortcut(Shortcut::key_only(Key::Y)),
        "edit.cut" => ActionSpec::new(EDIT_CUT, "Cut")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::cut()),
        "edit.copy" => ActionSpec::new(EDIT_COPY, "Copy")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::copy()),
        "edit.paste" => ActionSpec::new(EDIT_PASTE, "Paste")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::paste()),
        "edit.select_all" => ActionSpec::new(EDIT_SELECT_ALL, "Select all")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::select_all()),
        "edit.duplicate_cluster" => {
            ActionSpec::new(EDIT_DUPLICATE_CLUSTER, "Duplicate selected cluster")
                .category(CAT_EDITING)
                .default_shortcut(Shortcut::new(Modifier::Primary, Key::D))
        }
        "edit.erase_atoms" => ActionSpec::new(EDIT_ERASE_ATOMS, "Erase hovered or selected atoms")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::Backspace))
            .alternate_shortcut(Shortcut::key_only(Key::Delete)),
        "app.dismiss" => ActionSpec::new(APP_DISMISS, "Dismiss modal or clear selection")
            .category(CAT_EDITING)
            .default_shortcut(Shortcut::key_only(Key::Escape))
            .global(true),

        // Physics & Simulation
        "physics.play_pause" => {
            ActionSpec::new(PHYSICS_PLAY_PAUSE, "Play / pause simulation or trajectory")
                .category(CAT_PHYSICS)
                .default_shortcut(Shortcut::key_only(Key::Space))
        }
        "physics.relax" => ActionSpec::new(PHYSICS_RELAX, "Relax geometry (FIRE)")
            .category(CAT_PHYSICS)
            .default_shortcut(Shortcut::key_only(Key::F)),
        "physics.thermal_md" => ActionSpec::new(PHYSICS_THERMAL_MD, "Run 300 K thermal dynamics")
            .category(CAT_PHYSICS)
            .default_shortcut(Shortcut::key_only(Key::M)),

        other => ActionSpec::new(id, other),
    }
}

/// Creates an [`ActionRegistry`] seeded with every `eutactic` action's factory default.
#[must_use]
pub fn default_registry() -> ActionRegistry {
    let reg = ActionRegistry::new();
    for &id in ALL_ACTION_IDS {
        reg.register(spec_for(id));
    }
    reg
}

/// Formats `label` with `id`'s active shortcut (`"Label (⌘S)"`), or bare `label` if unbound.
#[must_use]
pub fn label_with_shortcut(label: &str, actions: &ActionRegistry, id: ActionId) -> String {
    match actions.shortcut_display(id) {
        Some(sc) => format!("{label} ({sc})"),
        None => label.to_owned(),
    }
}

/// Returns `true` when `key` + `mods` matches `id`'s factory alternate shortcut
/// AND `id` is still on its uncustomized factory default.
#[must_use]
pub fn matches_uncustomized_alternate(
    actions: &ActionRegistry,
    id: ActionId,
    key: Key,
    mods: Modifiers,
) -> bool {
    let Some(binding) = actions.binding(id) else {
        return false;
    };
    if binding.is_customized() {
        return false;
    }
    binding
        .alternate_shortcut
        .as_ref()
        .is_some_and(|alt| alt.matches(key, mods.ctrl, mods.shift, mods.alt, mods.meta))
}

/// Converts a physical keypress + modifiers into a platform-portable [`Shortcut`]
/// (`Modifier::Primary` for Cmd on macOS / Ctrl on Windows & Linux).
#[must_use]
pub fn shortcut_from_key_event(key: Key, mods: Modifiers) -> Shortcut {
    let mac = lumina::platform::mac_keyboard_conventions();
    let mut list = Vec::new();
    if mac {
        if mods.meta {
            list.push(Modifier::Primary);
        }
        if mods.ctrl {
            list.push(Modifier::Ctrl);
        }
    } else {
        if mods.ctrl {
            list.push(Modifier::Primary);
        }
        if mods.meta {
            list.push(Modifier::Cmd);
        }
    }
    if mods.alt {
        list.push(Modifier::Alt);
    }
    if mods.shift {
        list.push(Modifier::Shift);
    }
    Shortcut::with_modifiers(list, key).normalized()
}

// =============================================================================
// Persistence (`keybindings.json` / `localStorage`)
// =============================================================================

const KEYBINDINGS_SCHEMA_VERSION: u32 = 1;
#[cfg(target_arch = "wasm32")]
const WEB_KEYBINDINGS_KEY: &str = "eutactic.keybindings.v1";

/// On-disk / `localStorage` JSON format for persisted keybinding overrides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindingsFile {
    /// Format version (`1`).
    #[serde(default = "default_version")]
    pub version: u32,
    /// Map of action ID string to user-chosen shortcut (`None` = explicitly unbound).
    #[serde(default)]
    pub bindings: BTreeMap<String, Option<Shortcut>>,
}

fn default_version() -> u32 {
    KEYBINDINGS_SCHEMA_VERSION
}

impl Default for KeybindingsFile {
    fn default() -> Self {
        Self {
            version: KEYBINDINGS_SCHEMA_VERSION,
            bindings: BTreeMap::new(),
        }
    }
}

/// Returns the desktop file path for `keybindings.json`, if a config directory is available.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn keybindings_path() -> Option<std::path::PathBuf> {
    crate::preferences::config_dir().map(|dir| dir.join("keybindings.json"))
}

/// Human-readable storage location hint for the Keyboard Shortcuts dialog footer.
#[must_use]
pub fn storage_location_hint() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(path) = keybindings_path() {
            if let Some(home) = std::env::var_os("HOME") {
                let home_path = std::path::PathBuf::from(home);
                if let Ok(rel) = path.strip_prefix(&home_path) {
                    return format!("~/{}", rel.display());
                }
            }
            return path.display().to_string();
        }
        "Session only".to_owned()
    }
    #[cfg(target_arch = "wasm32")]
    {
        "Browser local storage".to_owned()
    }
}

/// Parses a `keybindings.json` string, returning an empty map on malformed input.
#[must_use]
pub fn parse_overrides_json(raw: &str) -> BTreeMap<String, Option<Shortcut>> {
    serde_json::from_str::<KeybindingsFile>(raw)
        .map(|f| f.bindings)
        .unwrap_or_default()
}

/// Serializes overrides into a pretty `KeybindingsFile` JSON string.
#[cfg(not(target_arch = "wasm32"))]
pub fn serialize_overrides_pretty(
    overrides: &BTreeMap<String, Option<Shortcut>>,
) -> Result<String, serde_json::Error> {
    let file = KeybindingsFile {
        version: KEYBINDINGS_SCHEMA_VERSION,
        bindings: overrides.clone(),
    };
    serde_json::to_string_pretty(&file)
}

/// Loads persisted user keybinding overrides (empty map if absent or unreadable).
#[must_use]
pub fn load_overrides() -> BTreeMap<String, Option<Shortcut>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(path) = keybindings_path() else {
            return BTreeMap::new();
        };
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return BTreeMap::new();
        };
        parse_overrides_json(&raw)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) else {
            return BTreeMap::new();
        };
        let Ok(Some(raw)) = storage.get_item(WEB_KEYBINDINGS_KEY) else {
            return BTreeMap::new();
        };
        parse_overrides_json(&raw)
    }
}

/// Persists only user overrides from `actions` to disk / `localStorage`.
/// Removes the backing file when all actions are back on factory defaults.
pub fn save_from_registry(actions: &ActionRegistry) -> Result<(), String> {
    save_overrides(&actions.overrides())
}

/// Persists `overrides` (removing the backing file / key when empty).
pub fn save_overrides(overrides: &BTreeMap<String, Option<Shortcut>>) -> Result<(), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(path) = keybindings_path() else {
            return Err("Could not determine the user configuration directory.".to_owned());
        };
        if overrides.is_empty() {
            match std::fs::remove_file(&path) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e) => {
                    return Err(format!(
                        "Could not remove default keybindings file '{}': {e}",
                        path.display()
                    ));
                }
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Could not create configuration folder: {e}"))?;
        }
        let json = serialize_overrides_pretty(overrides)
            .map_err(|e| format!("Could not serialize keyboard shortcuts: {e}"))?;
        std::fs::write(&path, json).map_err(|e| {
            format!(
                "Could not save keyboard shortcuts to '{}': {e}",
                path.display()
            )
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) else {
            return Ok(());
        };
        if overrides.is_empty() {
            let _ = storage.remove_item(WEB_KEYBINDINGS_KEY);
            return Ok(());
        }
        let file = KeybindingsFile {
            version: KEYBINDINGS_SCHEMA_VERSION,
            bindings: overrides.clone(),
        };
        let json = serde_json::to_string(&file)
            .map_err(|e| format!("Could not serialize keyboard shortcuts: {e}"))?;
        storage
            .set_item(WEB_KEYBINDINGS_KEY, &json)
            .map_err(|_| "Could not save keyboard shortcuts in browser storage.".to_owned())
    }
}

// =============================================================================
// Conflict Validation
// =============================================================================

/// Result of validating a proposed shortcut at assignment time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingConflict {
    /// Another action already uses this exact shortcut (either primary or active alternate).
    DirectCollision {
        /// Action ID currently holding the shortcut.
        action: ActionId,
        /// Plain-language name of the colliding action.
        name: String,
        /// Whether the collision hit an alternate default binding rather than the primary one.
        is_alternate: bool,
    },
    /// This chord is reserved by the operating system and the app will never receive it.
    OsReserved {
        /// Plain-language explanation of the OS reservation.
        reason: &'static str,
    },
    /// This global shortcut shadows a standard text-editing command.
    TextEditingShadow {
        /// Standard text-editing command name (e.g. `"Copy"`).
        action: &'static str,
    },
    /// Another bound shortcut shares the same key with a strict superset of modifiers.
    ModifierSubsetHint {
        /// Plain-language name of the related action.
        other_name: String,
        /// Related shortcut with more modifiers.
        other_shortcut: Shortcut,
    },
}

/// Validates `proposed` before assigning it to `for_action`.
#[must_use]
pub fn validate_binding(
    proposed: &Shortcut,
    for_action: ActionId,
    is_global: bool,
    bindings: &[ActionBinding],
) -> Vec<BindingConflict> {
    let norm = proposed.normalized();
    let mut conflicts = Vec::new();

    if let Some(reason) = os_reserved_reason(&norm) {
        conflicts.push(BindingConflict::OsReserved { reason });
    }

    for entry in bindings {
        if entry.id == for_action {
            continue;
        }
        if let Some(ref cur) = entry.current_shortcut {
            let cur_norm = cur.normalized();
            if cur_norm == norm {
                conflicts.push(BindingConflict::DirectCollision {
                    action: entry.id,
                    name: entry.display_name.clone(),
                    is_alternate: false,
                });
            } else if cur_norm.key == norm.key
                && !norm.modifiers.is_empty()
                && norm.modifiers.len() < cur_norm.modifiers.len()
                && norm
                    .modifiers
                    .iter()
                    .all(|m| cur_norm.modifiers.contains(m))
            {
                conflicts.push(BindingConflict::ModifierSubsetHint {
                    other_name: entry.display_name.clone(),
                    other_shortcut: cur_norm,
                });
            }
        }
        if !entry.is_customized()
            && let Some(ref alt) = entry.alternate_shortcut
            && alt.normalized() == norm
        {
            conflicts.push(BindingConflict::DirectCollision {
                action: entry.id,
                name: entry.display_name.clone(),
                is_alternate: true,
            });
        }
    }

    if is_global && let Some(action) = text_editing_shadow(&norm) {
        conflicts.push(BindingConflict::TextEditingShadow { action });
    }

    conflicts
}

/// Checks the platform-conditional OS-reserved shortcut deny-list.
fn os_reserved_reason(sc: &Shortcut) -> Option<&'static str> {
    let mac = lumina::platform::mac_keyboard_conventions();
    let has = |m: Modifier| sc.modifiers.contains(&m);
    let primary =
        has(Modifier::Primary) || (mac && has(Modifier::Cmd)) || (!mac && has(Modifier::Ctrl));
    let shift = has(Modifier::Shift);
    let alt = has(Modifier::Alt);
    let ctrl = has(Modifier::Ctrl);

    if mac {
        if primary && !shift && !alt && !ctrl {
            return match sc.key {
                Key::H => Some("Hide application on macOS"),
                Key::M => Some("Minimize window on macOS"),
                Key::Q => Some("Quit application on macOS"),
                Key::Tab => Some("Application switcher on macOS"),
                Key::Space => Some("Spotlight search on macOS"),
                _ => None,
            };
        }
        if primary && alt && !shift && !ctrl && sc.key == Key::H {
            return Some("Hide other applications on macOS");
        }
        if primary && shift && !alt && !ctrl {
            return match sc.key {
                Key::Num3 | Key::Num4 | Key::Num5 => Some("System screenshot on macOS"),
                _ => None,
            };
        }
        if primary && ctrl && !shift && !alt && sc.key == Key::Q {
            return Some("Lock screen on macOS");
        }
    } else {
        if has(Modifier::Cmd) {
            return Some("Super / OS key combination");
        }
        if primary && alt && !shift && sc.key == Key::Delete {
            return Some("System security screen");
        }
        if alt && !primary && !shift && sc.key == Key::Tab {
            return Some("Window switcher");
        }
        if alt && !primary && !shift && sc.key == Key::F4 {
            return Some("Close window");
        }
    }
    None
}

/// Checks whether a global shortcut overlaps standard text-editing commands.
fn text_editing_shadow(sc: &Shortcut) -> Option<&'static str> {
    let has_primary = sc.modifiers.contains(&Modifier::Primary);
    let has_shift = sc.modifiers.contains(&Modifier::Shift);
    let has_alt = sc.modifiers.contains(&Modifier::Alt);
    let has_ctrl = sc.modifiers.contains(&Modifier::Ctrl);

    if has_primary && !has_alt && !has_ctrl && !has_shift {
        return match sc.key {
            Key::A => Some("Select All"),
            Key::C => Some("Copy"),
            Key::V => Some("Paste"),
            Key::X => Some("Cut"),
            Key::Z => Some("Undo"),
            _ => None,
        };
    }
    if has_primary && has_shift && !has_alt && !has_ctrl && sc.key == Key::Z {
        return Some("Redo");
    }
    if !sc.modifiers.is_empty()
        && matches!(
            sc.key,
            Key::Left | Key::Right | Key::Up | Key::Down | Key::Backspace | Key::Delete
        )
    {
        return Some("Text cursor or deletion navigation");
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_contains_all_actions_without_overrides() {
        let reg = default_registry();
        assert_eq!(reg.bindings().len(), ALL_ACTION_IDS.len());
        assert_eq!(
            reg.shortcut(FILE_SAVE_PROJECT),
            Some(Shortcut::new(Modifier::Primary, Key::S).normalized())
        );
        assert!(!reg.has_overrides());
    }

    #[test]
    fn all_default_shortcuts_and_alternates_are_unique_and_not_os_reserved() {
        let reg = default_registry();
        let bindings = reg.bindings();
        for mac in [true, false] {
            lumina::platform::set_mac_keyboard_conventions(Some(mac));
            for b in &bindings {
                if let Some(ref sc) = b.default_shortcut {
                    let conflicts = validate_binding(sc, b.id, b.global, &bindings);
                    for c in &conflicts {
                        match c {
                            BindingConflict::DirectCollision { action, name, .. } => {
                                panic!(
                                    "default shortcut {} on {:?} collides with {:?} ({name})",
                                    sc.display(),
                                    b.id,
                                    action
                                );
                            }
                            BindingConflict::OsReserved { reason } => {
                                panic!(
                                    "default shortcut {} on {:?} is OS-reserved (mac={mac}): {reason}",
                                    sc.display(),
                                    b.id
                                );
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(ref alt) = b.alternate_shortcut {
                    let conflicts = validate_binding(alt, b.id, b.global, &bindings);
                    for c in &conflicts {
                        match c {
                            BindingConflict::DirectCollision { action, name, .. } => {
                                panic!(
                                    "alternate shortcut {} on {:?} collides with {:?} ({name})",
                                    alt.display(),
                                    b.id,
                                    action
                                );
                            }
                            BindingConflict::OsReserved { reason } => {
                                panic!(
                                    "alternate shortcut {} on {:?} is OS-reserved (mac={mac}): {reason}",
                                    alt.display(),
                                    b.id
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        lumina::platform::set_mac_keyboard_conventions(None);
    }

    #[test]
    fn validate_binding_detects_direct_alternate_and_os_conflicts() {
        let reg = default_registry();
        let bindings = reg.bindings();

        // Direct collision with Relax Geometry (F).
        let direct = validate_binding(
            &Shortcut::key_only(Key::F),
            PHYSICS_THERMAL_MD,
            false,
            &bindings,
        );
        assert!(direct.iter().any(|c| matches!(
            c,
            BindingConflict::DirectCollision {
                action,
                is_alternate: false,
                ..
            } if *action == PHYSICS_RELAX
        )));

        // Alternate collision with Undo's uncustomized alternate (Z).
        let alt = validate_binding(&Shortcut::key_only(Key::Z), TOOL_MOVE, false, &bindings);
        assert!(alt.iter().any(|c| matches!(
            c,
            BindingConflict::DirectCollision {
                action,
                is_alternate: true,
                ..
            } if *action == EDIT_UNDO
        )));

        // Once Undo is customized, its old alternate (Z) no longer collides.
        reg.set_shortcut(
            EDIT_UNDO,
            Some(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Alt],
                Key::Z,
            )),
        );
        let alt_after = validate_binding(
            &Shortcut::key_only(Key::Z),
            TOOL_MOVE,
            false,
            &reg.bindings(),
        );
        assert!(
            !alt_after
                .iter()
                .any(|c| matches!(c, BindingConflict::DirectCollision { .. }))
        );

        // OS-reserved checks.
        lumina::platform::set_mac_keyboard_conventions(Some(true));
        let mac_res = validate_binding(
            &Shortcut::new(Modifier::Primary, Key::Q),
            FILE_EXPORT,
            false,
            &bindings,
        );
        assert!(
            mac_res
                .iter()
                .any(|c| matches!(c, BindingConflict::OsReserved { .. }))
        );

        lumina::platform::set_mac_keyboard_conventions(Some(false));
        let win_res = validate_binding(
            &Shortcut::new(Modifier::Alt, Key::F4),
            FILE_EXPORT,
            false,
            &bindings,
        );
        assert!(
            win_res
                .iter()
                .any(|c| matches!(c, BindingConflict::OsReserved { .. }))
        );
        lumina::platform::set_mac_keyboard_conventions(None);
    }

    #[test]
    fn keybindings_json_round_trips_and_applies_overrides() {
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "physics.relax".to_owned(),
            Some(Shortcut::with_modifiers(
                [Modifier::Primary, Modifier::Shift],
                Key::F,
            )),
        );
        overrides.insert("tool.sculpt".to_owned(), None);
        overrides.insert(
            "tool.move".to_owned(),
            Some(Shortcut::key_only(Key::R)), // collides with uncustomized view.fit_camera
        );

        let json = serialize_overrides_pretty(&overrides).unwrap();
        let parsed = parse_overrides_json(&json);
        assert_eq!(parsed, overrides);

        // Malformed JSON safely yields empty defaults.
        assert!(parse_overrides_json("{not valid json").is_empty());

        let reg = default_registry();
        let collisions = reg.apply_overrides(&parsed);
        assert_eq!(collisions, vec![(TOOL_MOVE, VIEW_FIT_CAMERA)]);
        assert_eq!(reg.shortcut(TOOL_MOVE), Some(Shortcut::key_only(Key::R)));
        assert_eq!(reg.shortcut(VIEW_FIT_CAMERA), None);
        assert_eq!(reg.shortcut(TOOL_SCULPT), None);
        assert_eq!(
            reg.shortcut(PHYSICS_RELAX),
            Some(
                Shortcut::with_modifiers([Modifier::Primary, Modifier::Shift], Key::F).normalized()
            )
        );
    }
}

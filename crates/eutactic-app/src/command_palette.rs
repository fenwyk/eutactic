//! Universal `⌘K` Command Palette with plain-language intent search across creation, editing,
//! surface chemistry, live GPU physics, diagnostic lenses, and LAMMPS/SAMSON handoff.

use std::cell::RefCell;
use std::rc::Rc;

use eutactic_cad::{
    NewMachineTemplate, RecipePassivantKind, VisualDopingPreset, VisualPartTemplate,
    VisualSurfaceZone,
};
use lumina::{AlignItems, EventResult, Key, KeyEvent, Overflow, Radius, Role, Space, View, clone};
use lumina_ui::ActionId;
use lumina_ui::layout::{divider, hstack, label, vstack};
use lumina_ui::overlay::Modal;
use lumina_ui::theme::ThemeContext;
use lumina_ui::widgets::{
    ControlSize, badge, icon, interactive_surface, scroll_view, text_input, with_control_size,
};

use crate::icons;
use crate::keybindings;
use crate::preferences::{SizePreset, WorkspaceProfile};
use crate::renderer::{TransformGizmoMode, ViewportLens};
use crate::state::{WorkbenchMode, WorkbenchState, WorkbenchUi};

/// Identifier for each executable Command Palette action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandId {
    /// Open the New Machine starter wizard (`⌘N`).
    NewMachineWizard,
    /// Create a DRC-clean Rotary Sleeve Bearing.
    NewRotaryBearing,
    /// Create a DRC-clean Meshing Spur Gear Train.
    NewSpurGearTrain,
    /// Create a DRC-clean Compliant Flexure Stage.
    NewCompliantFlexure,
    /// Fork the active built-in preset into an editable `.eutactic.toml` recipe.
    ForkPresetToRecipe,
    /// Insert an auto-fitted `0.34 nm` concentric CNT sleeve.
    AddAutoFitCnt,
    /// Duplicate the selected recipe part with a clean clearance offset.
    DuplicatePart,
    /// Toggle solo visibility on the selected part.
    IsolatePart,
    /// Frame the 3D camera around the selected part.
    FocusSelectedPart,
    /// Toggle the 3D Move part transform gizmo (`W`).
    ToggleMoveGizmo,
    /// Toggle the 3D Rotate part transform gizmo (`E`).
    ToggleRotateGizmo,
    /// Toggle 3D Sculpt / live-FIRE local-patch displacer mode (`S`).
    ToggleSculptMode,
    /// Toggle Freehand Atom & Bond Draw mode (`A`).
    ToggleDrawMode,
    /// Toggle 3D Box / Shape Crystal Fill mode (`B`).
    ToggleShapeFillMode,
    /// Toggle 2D Drag Box / Marquee Selection mode (`Q`).
    ToggleBoxSelectMode,
    /// Open and focus the Composable Atom Selection Query bar (`⇧Q`).
    OpenSelectionQuery,
    /// Expand the current atom selection by 1 covalent bond hop.
    GrowSelectionByBond,
    /// Expand the current atom selection to complete connected molecules.
    ExpandSelectionToMolecules,
    /// Invert the current atom selection across the entire assembly.
    InvertAtomSelection,
    /// Frame the 3D viewport camera around the currently selected atoms.
    FrameAtomSelection,
    /// Open the Custom Crystal & Unit-Cell Editor modal (import .cif or author arbitrary unit cells).
    OpenUnitCellEditor,
    /// Start an empty 0-atom freehand sandbox canvas.
    StartEmptyFreehandCanvas,
    /// Toggle Simple (Beginner) Mode vs. Full Engineering Mode.
    ToggleSimpleMode,
    /// Open or close the 8-spoke Radial Tool Wheel overlay in the 3D viewport.
    ToggleRadialToolWheel,
    /// Capture the current 3D camera angle as a keyframe on the F9 Studio Camera Rail.
    AddCameraRailKeyframe,
    /// Play or stop live 3D camera flythrough preview along the F9 Studio Camera Rail.
    ToggleCameraRailPreview,
    /// Run 1-click bounded-radius local FIRE relaxation around the selected atom(s).
    SettleLocalPatch,
    /// Covalently graft an Adamantane Cage (`C₁₀H₁₅`) onto the selected atom and settle locally.
    GraftAdamantane,
    /// Covalently graft a DCB6Ge dimer deposition tooltip head onto the selected atom and settle locally.
    GraftDcb6GeTooltip,
    /// Export only the currently selected part as a standalone `.mmp` file.
    ExportSelectedPartMmp,
    /// Export only the currently selected part as a standalone `.mol2` file.
    ExportSelectedPartMol2,
    /// Passivate the inner bore (`≤ 12.5 Å`) with Fluorine (`F`).
    FluorinateInnerBore,
    /// Apply a valence-safe Silicon (`Si`) tension band on the outer rim (`≥ 14.5 Å`).
    DopeSiliconTensionBand,
    /// Link housing bore and concentric rotor via shared `[params]` at `3.4 Å`.
    LinkConcentricClearance,
    /// Scale assembly geometry and chemistry zones by `1.25×` with invariant vdW gaps.
    ScaleUp125,
    /// Scale assembly geometry and chemistry zones by `0.75×` with invariant vdW gaps.
    ScaleDown075,
    /// Expand the Surface Chemistry accordion and activate live 3D zone preview.
    OpenSurfaceChemistry,
    /// Run GPU FIRE energy minimization (`F`).
    RelaxFire,
    /// Run 300 K BAOAB Langevin thermal MD (`M`).
    ThermalMd300K,
    /// Run GPU full-atomistic driven MD (primary shafts actuated, follower gears free).
    DrivenFullAtomMd,
    /// Toggle the Atomic DRC diagnostics drawer (`D`).
    ToggleDrcDrawer,
    /// Switch 3D lens to standard CPK element colors.
    LensElementCpk,
    /// Switch 3D lens to inter-part Clearance Map.
    LensClearanceMap,
    /// Switch 3D lens to Atomic DRC violation highlighting.
    LensAtomicDrc,
    /// Switch 3D lens to per-atom Strain Energy heatmap.
    LensStrainEnergy,
    /// Switch 3D lens to 3D Relaxed Drift displacement heatmap.
    LensRelaxedDrift,
    /// Toggle the Cutaway Planes Inspector section.
    ToggleCutaways,
    /// Open the Export modal (`⌘E`).
    ExportModal,
    /// Toggle real-time Studio PCF shadows and hemisphere lighting.
    ToggleStudioShadows,
    /// Toggle live interactive WGSL path-traced viewport (fast impostors while orbiting, denoised GI on pause).
    ToggleLivePathTrace,
    /// Toggle the compact WebGPU neural denoiser on/off (turn off for raw unbiased Monte Carlo).
    TogglePathTraceDenoiser,
    /// Cycle viewport cavity ambient-occlusion shading (`Live GPU Neural` -> `Classic CPU` -> `Off`).
    CycleCavityAoMode,
    /// Cycle the 3D chemical element color palette (`Eutactic Studio` -> `Jmol` -> `MSEP` -> `PubChem` -> `Colorblind-Safe`).
    CycleElementPalette,
    /// Switch directly to a specific chemical element color palette.
    SetElementPalette(eutactic_core::ElementPalette),
    /// Cycle partial atomic charge model (`Neural DFT` / `Gasteiger` / `Off`).
    CyclePolarChargeMode,
    /// Toggle advisory Chemical Yield & Side-Reaction Risk DFM/CAM predictor (`Neural` / `Off`).
    ToggleChemicalYieldPredictor,
    /// Open Studio Still (`F9`) & Deterministic Turntable / Simulation Capture modal.
    OpenStudioCapture,
    /// Render a progressive WGSL path-traced studio still immediately (`.png`).
    QuickPathTracedStill,
    /// Open Compare Relaxed Structure (`⇧⌘L`).
    CompareRelaxed,
    /// Save unified `.eutactic` project bundle (`⌘S`).
    SaveProject,
    /// Snap selected part along closest atom normal to exact `0.34 nm` vdW clearance.
    SnapPartTo034Nm,
    /// Open Parametric Design-Space Sweep & Auto-Optimizer tab.
    OpenDesignSweep,
    /// Toggle the interactive Guided Nanomachine Build Playbook HUD.
    ToggleGuidedPlaybook,
    /// Carve the secondary crystal part out of the selected crystal part via CSG `Subtract` (`A − B`).
    SubtractCrystalPart,
    /// Save the current 3D orbit camera as this recipe's default hero view.
    SetRecipeHeroCamera,
    /// Play or pause the active simulation, trajectory, or factory playback (`Space`).
    PlayPauseSimulation,
    /// Switch to the Design studio workflow mode.
    SwitchModeDesign,
    /// Switch to the Place (Build / Mechanosynthesis) workflow mode.
    SwitchModePlace,
    /// Switch to the Simulate (Machine Co-Simulator) workflow mode.
    SwitchModeSimulate,
    /// Switch to the Factory (Additive Nanofactory) workflow mode.
    SwitchModeFactory,
    /// Undo the last atomic or recipe edit.
    UndoEdit,
    /// Redo the last undone edit.
    RedoEdit,
    /// Fit the 3D camera around the active assembly (`R`).
    FitCamera,
    /// Clear active atom, caliper, and part selection (`Esc`).
    ClearSelection,
    /// Toggle between Dark and Light appearance.
    ToggleTheme,
    /// Step global UI magnification up one preset (`⌘]`).
    IncreaseUiSize,
    /// Step global UI magnification down one preset (`⌘[`).
    DecreaseUiSize,
    /// Reset global UI magnification to Compact (`100%`, `⌘0`).
    ResetUiSize,
    /// Set global UI magnification directly to Compact (`100%`).
    SetUiSizeCompact,
    /// Set global UI magnification directly to Default (`117%`).
    SetUiSizeDefault,
    /// Set global UI magnification directly to Large (`133%`).
    SetUiSizeLarge,
    /// Set global UI magnification directly to Extra Large (`150%`).
    SetUiSizeExtraLarge,
    /// Open the Preferences dialog.
    OpenPreferences,
    /// Open Keyboard Shortcuts directory (`?`).
    OpenShortcuts,
}

/// Static descriptor for a searchable Command Palette entry.
#[derive(Debug, Clone, Copy)]
pub struct PaletteCommand {
    /// Action enum executed on click / Enter.
    pub id: CommandId,
    /// Primary plain-language title.
    pub title: &'static str,
    /// Short helpful description explaining what the command does.
    pub subtitle: &'static str,
    /// Category tag shown on the right.
    pub category: &'static str,
    /// Plain-language intent & domain keywords matched during fuzzy search.
    pub keywords: &'static str,
}

/// Complete ordered catalog of Command Palette actions.
pub const PALETTE_COMMANDS: &[PaletteCommand] = &[
    PaletteCommand {
        id: CommandId::NewMachineWizard,
        title: "New Machine Wizard…",
        subtitle: "Start a DRC-clean nanomechanical assembly from 5 starter architectures",
        category: "Create",
        keywords: "new machine starter wizard create blank block bearing gear flexure",
    },
    PaletteCommand {
        id: CommandId::NewRotaryBearing,
        title: "Create Rotary Sleeve Bearing",
        subtitle: "Diamondoid housing + concentric CNT rotor shaft at 0.34 nm clearance",
        category: "Create",
        keywords: "bearing rotary shaft sleeve tube create new",
    },
    PaletteCommand {
        id: CommandId::NewSpurGearTrain,
        title: "Create Meshing Spur Gear Train",
        subtitle: "Two coupled 8-tooth diamondoid spur gears at exact vdW clearance",
        category: "Create",
        keywords: "gear spur train tooth mesh rotation create new",
    },
    PaletteCommand {
        id: CommandId::NewCompliantFlexure,
        title: "Create Compliant Flexure Stage",
        subtitle: "Anchored diamondoid guide rail + compliant linear flexure shuttle",
        category: "Create",
        keywords: "flexure stage linear guide compliant spring create new",
    },
    PaletteCommand {
        id: CommandId::ForkPresetToRecipe,
        title: "Fork Current Preset as Editable Recipe",
        subtitle: "Convert read-only showcase preset into editable .eutactic.toml CAD",
        category: "Edit",
        keywords: "fork recipe toml edit unlock preset",
    },
    PaletteCommand {
        id: CommandId::AddAutoFitCnt,
        title: "Insert Auto-Fit Concentric CNT (0.34 nm)",
        subtitle: "Add an armchair carbon nanotube sized automatically for the selected bore",
        category: "Parts",
        keywords: "cnt nanotube shaft sleeve autofit clearance bore concentric",
    },
    PaletteCommand {
        id: CommandId::DuplicatePart,
        title: "Duplicate Selected Part",
        subtitle: "Clone the selected part with an automatic non-clashing clearance offset",
        category: "Parts",
        keywords: "duplicate clone copy part",
    },
    PaletteCommand {
        id: CommandId::IsolatePart,
        title: "Isolate Selected Part / Show All Parts",
        subtitle: "Hide every other part to inspect buried shafts or teeth, or restore all",
        category: "View",
        keywords: "isolate solo hide show all parts visibility focus",
    },
    PaletteCommand {
        id: CommandId::FocusSelectedPart,
        title: "Focus Camera on Selected Part",
        subtitle: "Frame the 3D viewport camera squarely around the selected part",
        category: "View",
        keywords: "focus camera frame center zoom part",
    },
    PaletteCommand {
        id: CommandId::ToggleMoveGizmo,
        title: "Toggle 3D Move Gizmo",
        subtitle: "Drag X/Y/Z axis arrows with real-time Min Inter-Part Clearance readout",
        category: "Parts",
        keywords: "move translate gizmo arrows position drag",
    },
    PaletteCommand {
        id: CommandId::ToggleRotateGizmo,
        title: "Toggle 3D Rotate Gizmo",
        subtitle: "Drag X/Y/Z rotation rings with live clearance feedback",
        category: "Parts",
        keywords: "rotate spin gizmo rings angle orientation",
    },
    PaletteCommand {
        id: CommandId::ToggleSculptMode,
        title: "Toggle 3D Sculpt / Live FIRE Displacer Mode",
        subtitle: "Drag any atom in the view plane with real-time bounded-radius FIRE relaxation",
        category: "Edit",
        keywords: "sculpt displacer drag atom fire live relax pull bend interactive",
    },
    PaletteCommand {
        id: CommandId::ToggleDrawMode,
        title: "Freehand Atom & Bond Draw Mode",
        subtitle: "Click atoms or hydrogens to grow molecules, drag atom to atom to bond, or click space to drop",
        category: "Edit",
        keywords: "freehand draw atom bond build molecule click sketch msep",
    },
    PaletteCommand {
        id: CommandId::ToggleShapeFillMode,
        title: "3D Box / Cylinder / Sphere Crystal Fill Mode",
        subtitle: "Drag 3D wireframe handles and fill or carve passivated crystal volumes",
        category: "Parts",
        keywords: "box fill shape crystal cylinder sphere wireframe carve hollow",
    },
    PaletteCommand {
        id: CommandId::ToggleBoxSelectMode,
        title: "2D Box / Marquee Atom Selection Mode",
        subtitle: "Drag a selection box over atoms or double-click to select a whole molecule",
        category: "Edit",
        keywords: "box select marquee lasso cluster molecule copy paste",
    },
    PaletteCommand {
        id: CommandId::StartEmptyFreehandCanvas,
        title: "New Empty Freehand Canvas",
        subtitle: "Start a blank 0-atom sandbox ready for freehand drawing and 3D Box Fill",
        category: "Parts",
        keywords: "empty blank freehand canvas scratch new sandbox",
    },
    PaletteCommand {
        id: CommandId::ToggleSimpleMode,
        title: "Toggle Simple (Beginner) / Engineering Mode",
        subtitle: "Switch between the streamlined beginner builder and the full engineering workbench",
        category: "View",
        keywords: "simple beginner mode easy basic engineering workspace preference",
    },
    PaletteCommand {
        id: CommandId::ToggleRadialToolWheel,
        title: "Radial Tool Wheel (Quick Ring Menu)",
        subtitle: "Open the 8-spoke viewport tool ring for Draw, Box Fill, Sculpt, Relax, MD, Move, Select, and Rotate",
        category: "View",
        keywords: "radial wheel ring pie menu quick tools simple mode spacebar msep",
    },
    PaletteCommand {
        id: CommandId::AddCameraRailKeyframe,
        title: "Add Camera Rail Keyframe (F9 Video)",
        subtitle: "Capture the current 3D camera angle into the smooth keyframed video path",
        category: "View",
        keywords: "camera rail keyframe video flythrough spline path f9 studio movie",
    },
    PaletteCommand {
        id: CommandId::ToggleCameraRailPreview,
        title: "Preview Camera Rail Flythrough",
        subtitle: "Play or stop a live 3D camera flythrough along your authored F9 keyframes",
        category: "View",
        keywords: "camera rail preview flythrough play spline animation f9 video",
    },
    PaletteCommand {
        id: CommandId::OpenSelectionQuery,
        title: "Atom Selection Query Bar (Composable Filter)",
        subtitle: "Select atoms with composable expressions like element:F and within 4A of part:rotor",
        category: "Edit",
        keywords: "select query filter nsl expression element within strain drc clearance charge named set",
    },
    PaletteCommand {
        id: CommandId::GrowSelectionByBond,
        title: "Grow Atom Selection (+1 Bond Hop)",
        subtitle: "Expand the current atom selection to directly bonded covalent neighbors",
        category: "Edit",
        keywords: "select grow expand bonds neighborhood covalent hop",
    },
    PaletteCommand {
        id: CommandId::ExpandSelectionToMolecules,
        title: "Expand Selection to Whole Molecules",
        subtitle: "Select complete covalently connected molecules containing any selected atom",
        category: "Edit",
        keywords: "select molecule connected component expand cluster",
    },
    PaletteCommand {
        id: CommandId::InvertAtomSelection,
        title: "Invert Atom Selection",
        subtitle: "Swap selected and unselected atoms across the active assembly",
        category: "Edit",
        keywords: "select invert complement flip not",
    },
    PaletteCommand {
        id: CommandId::FrameAtomSelection,
        title: "Frame Selected Atoms in Viewport",
        subtitle: "Zoom the 3D camera smoothly onto the bounding sphere of the active selection",
        category: "View",
        keywords: "select frame zoom focus camera bounds",
    },
    PaletteCommand {
        id: CommandId::OpenUnitCellEditor,
        title: "Custom Crystal & Unit-Cell Editor (Import CIF…)",
        subtitle: "Import symmetry-expanded .cif crystals or author arbitrary (a, b, c, α, β, γ) tiling motifs",
        category: "Build",
        keywords: "crystal unit cell cif motif lattice hexagonal quartz graphite bn custom box fill",
    },
    PaletteCommand {
        id: CommandId::SettleLocalPatch,
        title: "Settle Local Patch Around Selected Atom (FIRE)",
        subtitle: "Relax the 2-hop covalent neighborhood around selected atom(s) in milliseconds",
        category: "Edit",
        keywords: "settle local patch fire relax junction strain motif",
    },
    PaletteCommand {
        id: CommandId::GraftAdamantane,
        title: "Graft Adamantane Cage (C₁₀H₁₅) & Settle",
        subtitle: "Covalently attach a rigid tetrahedral diamondoid cage onto the selected atom",
        category: "Edit",
        keywords: "graft motif adamantane cage diamondoid attach build bottom up",
    },
    PaletteCommand {
        id: CommandId::GraftDcb6GeTooltip,
        title: "Graft DCB6Ge Tooltip Head (GeC₂) & Settle",
        subtitle: "Covalently attach a Freitas-Merkle GeC₂ mechanosynthetic tooltip head",
        category: "Edit",
        keywords: "graft motif dcb6ge tooltip germanium dimer mechanosynthesis tip",
    },
    PaletteCommand {
        id: CommandId::ExportSelectedPartMmp,
        title: "Export Selected Part (.mmp)…",
        subtitle: "Save only the selected sculpted part as a centered NanoEngineer-1 file for recipes",
        category: "Export",
        keywords: "export part standalone mmp nanoengineer sculpted import reusable",
    },
    PaletteCommand {
        id: CommandId::ExportSelectedPartMol2,
        title: "Export Selected Part (.mol2)…",
        subtitle: "Save only the selected sculpted part as a bond-preserving Tripos .mol2 file",
        category: "Export",
        keywords: "export part standalone mol2 tripos samson sculpted import reusable",
    },
    PaletteCommand {
        id: CommandId::FluorinateInnerBore,
        title: "Passivate Inner Bore with Fluorine (F)",
        subtitle: "Apply low-friction Teflon-like C–F coating on Inner Bore ≤ 12.5 Å",
        category: "Chemistry",
        keywords: "passivate fluorine teflon ptfe bore raceway friction cold weld dangling",
    },
    PaletteCommand {
        id: CommandId::DopeSiliconTensionBand,
        title: "Dope Outer Rim with Silicon (Si) Tension Band",
        subtitle: "Valence-safe 4-bond Si substitution on Outer Rim ≥ 14.5 Å (0 DRC errors)",
        category: "Chemistry",
        keywords: "dope silicon si heteroatomic strain tension band rim",
    },
    PaletteCommand {
        id: CommandId::LinkConcentricClearance,
        title: "Link Concentric Clearance (3.4 Å Shared Params)",
        subtitle: "Bind housing bore and inner rotor via [params] with passivant protrusion compensation",
        category: "Chemistry",
        keywords: "link gap clearance parametric params bore vdw shaft",
    },
    PaletteCommand {
        id: CommandId::ScaleUp125,
        title: "Scale Assembly 1.25× (Invariant vdW Gap)",
        subtitle: "Grow machine geometry and chemistry zones 1.25× while locking 3.4 Å gap",
        category: "Chemistry",
        keywords: "scale resize bigger larger 1.25 multi-scale invariant gap",
    },
    PaletteCommand {
        id: CommandId::ScaleDown075,
        title: "Scale Assembly 0.75× (Invariant vdW Gap)",
        subtitle: "Shrink machine geometry and chemistry zones 0.75× while locking 3.4 Å gap",
        category: "Chemistry",
        keywords: "scale resize smaller shrink 0.75 multi-scale invariant gap",
    },
    PaletteCommand {
        id: CommandId::OpenSurfaceChemistry,
        title: "Open Surface Chemistry, Weld & Scale (3D Zone Preview)",
        subtitle: "Expand chemistry accordion and show live glowing 3D zone boundary ring",
        category: "Chemistry",
        keywords: "surface chemistry weld smoothunion preview ring zone passivate dope",
    },
    PaletteCommand {
        id: CommandId::RelaxFire,
        title: "Relax Geometry (GPU FIRE Minimization)",
        subtitle: "Relieve covalent bond strain and settle atoms into equilibrium",
        category: "Physics",
        keywords: "relax fire minimize energy strain equilibrium optimize",
    },
    PaletteCommand {
        id: CommandId::ThermalMd300K,
        title: "Run 300 K Thermal MD (Langevin Dynamics)",
        subtitle: "Simulate room-temperature thermal vibration on the GPU",
        category: "Physics",
        keywords: "md molecular dynamics 300k thermal temperature heat langevin",
    },
    PaletteCommand {
        id: CommandId::DrivenFullAtomMd,
        title: "Run Driven Full-Atom MD (Tooth-Contact Dynamics)",
        subtitle: "Drive primary shafts on the GPU while follower gears spin via interatomic contact",
        category: "Physics",
        keywords: "md driven gear rotate torque full-atom contact samson dynamics",
    },
    PaletteCommand {
        id: CommandId::ToggleDrcDrawer,
        title: "Toggle Atomic DRC Diagnostics Drawer",
        subtitle: "Inspect clashes, dangling bonds, bond strain, and one-click Auto-Fix actions",
        category: "Physics",
        keywords: "drc design rule check clash dangling error warning fix",
    },
    PaletteCommand {
        id: CommandId::LensElementCpk,
        title: "Lens: Element (CPK Colors)",
        subtitle: "Standard chemical element coloring (C gray, H white, F emerald, Si tan)",
        category: "View",
        keywords: "lens color cpk element default",
    },
    PaletteCommand {
        id: CommandId::LensClearanceMap,
        title: "Lens: Inter-Part Clearance Map",
        subtitle: "Highlight bearing & gear gaps (< 2.6 Å clash, 3.2–3.8 Å ideal emerald)",
        category: "View",
        keywords: "lens clearance gap clash bearing color map heatmap",
    },
    PaletteCommand {
        id: CommandId::LensAtomicDrc,
        title: "Lens: Atomic DRC Violations",
        subtitle: "Dim healthy atoms and highlight errors (red) and warnings (amber)",
        category: "View",
        keywords: "lens drc error warning violation highlight",
    },
    PaletteCommand {
        id: CommandId::LensStrainEnergy,
        title: "Lens: Strain Energy Heatmap",
        subtitle: "Color every atom by covalent and steric strain energy (eV/atom)",
        category: "View",
        keywords: "lens strain stress energy heatmap",
    },
    PaletteCommand {
        id: CommandId::LensRelaxedDrift,
        title: "Lens: 3D Relaxed Drift Heatmap",
        subtitle: "Color atoms by LAMMPS/SAMSON displacement vs. ideal CAD (0 → 0.55 Å)",
        category: "View",
        keywords: "lens drift rmsd relaxed lammps samson heatmap displacement",
    },
    PaletteCommand {
        id: CommandId::ToggleCutaways,
        title: "Toggle Cutaway Planes Section",
        subtitle: "Expand cross-section X/Y/Z slice sliders and Hide Surface Hydrogens",
        category: "View",
        keywords: "cutaway slice cross section hydrogens hide",
    },
    PaletteCommand {
        id: CommandId::ExportModal,
        title: "Export to LAMMPS, SAMSON, GROMACS, OpenMM…",
        subtitle: "Stream simulation-ready LAMMPS decks, SAMSON .mol2 + .py bundles & review packages",
        category: "Export",
        keywords: "export lammps samson mol2 pdb gromacs openmm reaxff mace mlip",
    },
    PaletteCommand {
        id: CommandId::ToggleStudioShadows,
        title: "Toggle Studio Shadows (Real-Time PCF)",
        subtitle: "Enable 2048² analytical directional cast shadows and studio hemisphere fill",
        category: "View",
        keywords: "studio shadow lighting pcf realistic depth presentation render",
    },
    PaletteCommand {
        id: CommandId::ToggleLivePathTrace,
        title: "Toggle Live Path-Traced Viewport (WGSL GI)",
        subtitle: "Fast impostors while orbiting, automatic 4–16 spp denoised multi-bounce GI on pause",
        category: "View",
        keywords: "pathtrace raytrace gi studio live viewport denoise global illumination",
    },
    PaletteCommand {
        id: CommandId::TogglePathTraceDenoiser,
        title: "Toggle Neural Path-Trace Denoiser",
        subtitle: "Switch between the compact 79 KB WebGPU U-Net denoiser and raw unbiased Monte Carlo",
        category: "View",
        keywords: "denoise denoiser neural unet monte carlo raw pathtrace opt-out",
    },
    PaletteCommand {
        id: CommandId::CycleCavityAoMode,
        title: "Cycle Cavity Shading Mode (Live GPU Neural / Classic CPU / Off)",
        subtitle: "Switch between live 2.6 KB GPU multi-bounce cavity AO, static CPU AO, or flat unoccluded shading",
        category: "View",
        keywords: "ao ambient occlusion cavity shadow gpu neural shading opt-out",
    },
    PaletteCommand {
        id: CommandId::CycleElementPalette,
        title: "Cycle Element Color Palette (Studio / Jmol / MSEP / PubChem / Colorblind)",
        subtitle: "Switch chemical element CPK colors across both interactive impostors and studio path tracing",
        category: "View",
        keywords: "palette color atom element cpk jmol msep pubchem colorblind okabe theme",
    },
    PaletteCommand {
        id: CommandId::SetElementPalette(eutactic_core::ElementPalette::EutacticStudio),
        title: "Element Palette: Eutactic Studio (Default)",
        subtitle: "Studio-tuned CPK colors calibrated for Lattice dark and light optical-bench backdrops",
        category: "View",
        keywords: "palette color atom element cpk studio default eutactic",
    },
    PaletteCommand {
        id: CommandId::SetElementPalette(eutactic_core::ElementPalette::JmolCpk),
        title: "Element Palette: Jmol / Classic CPK",
        subtitle: "Classic Jmol CPK element colors familiar to Avogadro, PyMOL, and ChimeraX users",
        category: "View",
        keywords: "palette color atom element cpk jmol classic avogadro pymol chimerax",
    },
    PaletteCommand {
        id: CommandId::SetElementPalette(eutactic_core::ElementPalette::MsepHighContrast),
        title: "Element Palette: High-Contrast (MSEP)",
        subtitle: "Deep indigo carbon and warm gold hydrogen palette inspired by MSEP.one",
        category: "View",
        keywords: "palette color atom element msep high contrast drexler indigo gold",
    },
    PaletteCommand {
        id: CommandId::SetElementPalette(eutactic_core::ElementPalette::PubChem),
        title: "Element Palette: PubChem",
        subtitle: "PubChem 3D viewer palette with dark charcoal carbon and crisp primary heteroatoms",
        category: "View",
        keywords: "palette color atom element pubchem cpk charcoal",
    },
    PaletteCommand {
        id: CommandId::SetElementPalette(eutactic_core::ElementPalette::ColorblindSafe),
        title: "Element Palette: Colorblind-Safe (Okabe-Ito)",
        subtitle: "Deuteranopia- and protanopia-safe element palette separating O, F, Cl, Si, and N cleanly",
        category: "View",
        keywords: "palette color atom element colorblind accessibility okabe ito deuteranopia protanopia",
    },
    PaletteCommand {
        id: CommandId::CyclePolarChargeMode,
        title: "Cycle Polar Surface Charge Model (Neural DFT / Gasteiger / Off)",
        subtitle: "Switch between 15 KB PBE/def2-SVP DFT neural partial charges, Classic Gasteiger, or nonpolar Off",
        category: "Physics",
        keywords: "polar charge electrostatic dipole gasteiger dft wolf surface opt-out",
    },
    PaletteCommand {
        id: CommandId::ToggleChemicalYieldPredictor,
        title: "Toggle Chemical Yield & Side-Reaction Risk Predictor (DFM/CAM)",
        subtitle: "Toggle 33 KB hybrid-DFT advisory yield heatmap and CAM risk ranking on or off (geometry only)",
        category: "Physics",
        keywords: "yield risk side reaction dfm cam neural orb3 advisory opt-out",
    },
    PaletteCommand {
        id: CommandId::OpenStudioCapture,
        title: "Studio Still & Turntable Capture…",
        subtitle: "Render WGSL path-traced stills (F9), 360° turntables & simulation APNGs",
        category: "Export",
        keywords: "studio still pathtrace raytrace turntable video apng png capture render",
    },
    PaletteCommand {
        id: CommandId::QuickPathTracedStill,
        title: "Quick Render Path-Traced Studio Still (.png)",
        subtitle: "Trace a 32-spp multi-bounce soft-shadow studio PNG of the current view",
        category: "Export",
        keywords: "pathtrace raytrace still png photo publication render quick",
    },
    PaletteCommand {
        id: CommandId::CompareRelaxed,
        title: "Compare Relaxed Structure (LAMMPS / SAMSON)…",
        subtitle: "Import relaxed .mol2/.pdb/.xyz/.lammpstrj and audit RMSD, bond diffs & DRC",
        category: "Export",
        keywords: "compare relaxed roundtrip verify rmsd lammps samson drift",
    },
    PaletteCommand {
        id: CommandId::SaveProject,
        title: "Save Project Bundle (.eutactic)…",
        subtitle: "Persist recipe, edits, calipers, camera views, and verified MotifCache",
        category: "Export",
        keywords: "save project bundle file archive",
    },
    PaletteCommand {
        id: CommandId::SnapPartTo034Nm,
        title: "Snap Selected Part to 0.34 nm vdW Contact",
        subtitle: "Slide selected part along exact closest-atom normal to hit 3.40 Å sliding clearance",
        category: "Parts",
        keywords: "snap contact 0.34 3.4 clearance align gap closest beam",
    },
    PaletteCommand {
        id: CommandId::OpenDesignSweep,
        title: "Open Parametric Design-Space Sweep & Auto-Optimizer",
        subtitle: "Sweep any recipe parameter to plot DRC, clearance, and energy per atom",
        category: "Physics",
        keywords: "sweep optimize trade space chart curve bore clearance parameter",
    },
    PaletteCommand {
        id: CommandId::SubtractCrystalPart,
        title: "Boolean Cut / Subtract Part (A − B)",
        subtitle: "Carve another crystal part out of the selected part to make cutaway windows or notches",
        category: "Parts",
        keywords: "cut subtract boolean carve pocket cutaway window notch csg",
    },
    PaletteCommand {
        id: CommandId::SetRecipeHeroCamera,
        title: "Set Recipe Hero Camera View",
        subtitle: "Save current 3D orbit angle as the recipe's default opening camera view",
        category: "View",
        keywords: "camera hero view angle default azimuth framing cutaway recipe",
    },
    PaletteCommand {
        id: CommandId::PlayPauseSimulation,
        title: "Play / Pause Simulation or Trajectory",
        subtitle: "Start or pause live multibody machine simulation, trajectory, or factory growth",
        category: "Physics",
        keywords: "play pause start stop run simulation trajectory factory space",
    },
    PaletteCommand {
        id: CommandId::SwitchModeDesign,
        title: "Switch to Design Mode",
        subtitle: "Design parts, inspect clearances, run relaxation, and edit recipes",
        category: "Mode",
        keywords: "mode design cad drc recipe workspace",
    },
    PaletteCommand {
        id: CommandId::SwitchModePlace,
        title: "Switch to Place (Mechanosynthesis) Mode",
        subtitle: "Run step-by-step reactive covalent placement with live tool-tips",
        category: "Mode",
        keywords: "mode place build mechanosynthesis tooltip deposit abstract",
    },
    PaletteCommand {
        id: CommandId::SwitchModeSimulate,
        title: "Switch to Simulate (Machine Co-Simulator) Mode",
        subtitle: "Simulate coupled multi-part nanomachines live with atomic contact",
        category: "Mode",
        keywords: "mode simulate machine dynamics motor bearing gear physics",
    },
    PaletteCommand {
        id: CommandId::SwitchModeFactory,
        title: "Switch to Factory (Additive Nanofactory) Mode",
        subtitle: "Compile and animate layer-by-layer additive nanofactory builds",
        category: "Mode",
        keywords: "mode factory cam additive grow nanofactory",
    },
    PaletteCommand {
        id: CommandId::UndoEdit,
        title: "Undo Last Edit",
        subtitle: "Step backward through atomic, transform, relaxation, and recipe edits",
        category: "Edit",
        keywords: "undo revert back history",
    },
    PaletteCommand {
        id: CommandId::RedoEdit,
        title: "Redo Edit",
        subtitle: "Reapply the most recently undone edit",
        category: "Edit",
        keywords: "redo forward history",
    },
    PaletteCommand {
        id: CommandId::FitCamera,
        title: "Fit Camera to Assembly",
        subtitle: "Reset orbit camera framing to show the entire assembly cleanly",
        category: "View",
        keywords: "fit camera reset frame center view zoom",
    },
    PaletteCommand {
        id: CommandId::ClearSelection,
        title: "Clear Selection",
        subtitle: "Deselect the active part, selected atoms, and 3D caliper measurements",
        category: "Edit",
        keywords: "clear deselect selection part atom caliper",
    },
    PaletteCommand {
        id: CommandId::ToggleTheme,
        title: "Toggle Dark / Light Appearance",
        subtitle: "Switch between dark and light Lattice workbench themes",
        category: "View",
        keywords: "theme dark light appearance color mode",
    },
    PaletteCommand {
        id: CommandId::IncreaseUiSize,
        title: "Increase UI Size",
        subtitle: "Step UI magnification up for larger icons, controls, and text",
        category: "View",
        keywords: "ui size magnification zoom scale bigger larger icons text accessibility",
    },
    PaletteCommand {
        id: CommandId::DecreaseUiSize,
        title: "Decrease UI Size",
        subtitle: "Step UI magnification down for denser workbench chrome",
        category: "View",
        keywords: "ui size magnification zoom scale smaller compact density",
    },
    PaletteCommand {
        id: CommandId::ResetUiSize,
        title: "Reset UI Size (Compact 100%)",
        subtitle: "Return UI magnification to the default 100% compact CAD scale",
        category: "View",
        keywords: "ui size magnification zoom scale reset 100 compact default",
    },
    PaletteCommand {
        id: CommandId::SetUiSizeCompact,
        title: "UI Size: Compact (100%)",
        subtitle: "Switch UI magnification directly to Compact (12 px body)",
        category: "View",
        keywords: "ui size magnification zoom scale compact 100 dense",
    },
    PaletteCommand {
        id: CommandId::SetUiSizeDefault,
        title: "UI Size: Default (117%)",
        subtitle: "Switch UI magnification directly to Default (14 px body)",
        category: "View",
        keywords: "ui size magnification zoom scale default standard medium 117",
    },
    PaletteCommand {
        id: CommandId::SetUiSizeLarge,
        title: "UI Size: Large (133%)",
        subtitle: "Switch UI magnification directly to Large (16 px body)",
        category: "View",
        keywords: "ui size magnification zoom scale large big 133 icons",
    },
    PaletteCommand {
        id: CommandId::SetUiSizeExtraLarge,
        title: "UI Size: Extra Large (150%)",
        subtitle: "Switch UI magnification directly to Extra Large (18 px body)",
        category: "View",
        keywords: "ui size magnification zoom scale extra large xl 150 accessibility",
    },
    PaletteCommand {
        id: CommandId::OpenPreferences,
        title: "Open Preferences…",
        subtitle: "Configure theme, display units, render style, frame rate limit, and workspace mode",
        category: "View",
        keywords: "preferences settings options units fps theme profile",
    },
    PaletteCommand {
        id: CommandId::ToggleGuidedPlaybook,
        title: "Toggle Guided Nanomachine Build Playbook",
        subtitle: "Show or hide the interactive 5-step newcomer checklist HUD",
        category: "View",
        keywords: "guide tutorial onboarding playbook learn steps beginner newcomer",
    },
    PaletteCommand {
        id: CommandId::OpenShortcuts,
        title: "Keyboard Shortcuts Directory",
        subtitle: "Browse all navigation, physics, editing, and authoring shortcuts",
        category: "View",
        keywords: "shortcuts keys hotkeys help reference",
    },
];

/// Returns the remappable [`ActionId`] associated with a Command Palette entry, if any.
#[must_use]
pub fn command_action_id(id: CommandId) -> Option<ActionId> {
    match id {
        CommandId::NewMachineWizard => Some(keybindings::FILE_NEW_MACHINE),
        CommandId::ToggleMoveGizmo => Some(keybindings::TOOL_MOVE),
        CommandId::ToggleRotateGizmo => Some(keybindings::TOOL_ROTATE),
        CommandId::ToggleSculptMode => Some(keybindings::TOOL_SCULPT),
        CommandId::ToggleDrawMode => Some(keybindings::TOOL_DRAW),
        CommandId::ToggleShapeFillMode => Some(keybindings::TOOL_SHAPE_FILL),
        CommandId::ToggleBoxSelectMode => Some(keybindings::TOOL_BOX_SELECT),
        CommandId::OpenSelectionQuery => Some(keybindings::EDIT_SELECTION_QUERY),
        CommandId::RelaxFire => Some(keybindings::PHYSICS_RELAX),
        CommandId::ThermalMd300K => Some(keybindings::PHYSICS_THERMAL_MD),
        CommandId::ToggleDrcDrawer => Some(keybindings::VIEW_DRAWER),
        CommandId::ExportModal => Some(keybindings::FILE_EXPORT),
        CommandId::OpenStudioCapture => Some(keybindings::FILE_STUDIO_CAPTURE),
        CommandId::CompareRelaxed => Some(keybindings::FILE_COMPARE_RELAXED),
        CommandId::SaveProject => Some(keybindings::FILE_SAVE_PROJECT),
        CommandId::PlayPauseSimulation => Some(keybindings::PHYSICS_PLAY_PAUSE),
        CommandId::UndoEdit => Some(keybindings::EDIT_UNDO),
        CommandId::RedoEdit => Some(keybindings::EDIT_REDO),
        CommandId::FitCamera => Some(keybindings::VIEW_FIT_CAMERA),
        CommandId::ClearSelection => Some(keybindings::APP_DISMISS),
        CommandId::IncreaseUiSize => Some(keybindings::VIEW_UI_SCALE_UP),
        CommandId::DecreaseUiSize => Some(keybindings::VIEW_UI_SCALE_DOWN),
        CommandId::ResetUiSize => Some(keybindings::VIEW_UI_SCALE_RESET),
        CommandId::OpenPreferences => Some(keybindings::APP_PREFERENCES),
        CommandId::OpenShortcuts => Some(keybindings::APP_KEYBOARD_SHORTCUTS),
        _ => None,
    }
}

/// Filters [`PALETTE_COMMANDS`] by whitespace-separated case-insensitive query tokens.
#[must_use]
pub fn filter_palette_commands(query: &str) -> Vec<&'static PaletteCommand> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return PALETTE_COMMANDS.iter().collect();
    }
    PALETTE_COMMANDS
        .iter()
        .filter(|cmd| {
            let haystack = format!(
                "{} {} {} {}",
                cmd.title, cmd.subtitle, cmd.category, cmd.keywords
            )
            .to_ascii_lowercase();
            tokens.iter().all(|t| haystack.contains(t.as_str()))
        })
        .collect()
}

/// Executes a [`CommandId`] and closes the Command Palette.
pub fn execute_palette_command(
    id: CommandId,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    ui.cmd_palette_open.set(false);
    match id {
        CommandId::NewMachineWizard => ui.open_new_machine_dialog(state),
        CommandId::NewRotaryBearing => {
            create_template_cmd(NewMachineTemplate::RotaryBearing, state, ui);
        }
        CommandId::NewSpurGearTrain => {
            create_template_cmd(NewMachineTemplate::SpurGearTrain, state, ui);
        }
        CommandId::NewCompliantFlexure => {
            create_template_cmd(NewMachineTemplate::CompliantFlexure, state, ui);
        }
        CommandId::ForkPresetToRecipe => {
            let res = state.borrow_mut().fork_preset_as_editable_recipe();
            match res {
                Ok((name, toml)) => {
                    ui.preset_select.selected_signal().set(None);
                    ui.sync_recipe_editor_text(&toml);
                    if let Some(ref rec) = state.borrow().active_recipe {
                        ui.sync_recipe_param_inputs(rec);
                    }
                    ui.sync_selected_part_inputs(&state.borrow());
                    let _ = ui
                        .toasts
                        .success(format!("Forked '{name}' as editable recipe"));
                }
                Err(err) => {
                    let _ = ui.toasts.error(err);
                }
            }
            ui.bump_scene();
        }
        CommandId::AddAutoFitCnt => {
            let res = state
                .borrow_mut()
                .visual_add_part(VisualPartTemplate::AutoFitCntSleeve);
            report_visual_result(res, state, ui);
        }
        CommandId::DuplicatePart => {
            let Some(idx) = require_selected_part_idx(state, ui) else {
                return;
            };
            let res = state.borrow_mut().visual_duplicate_part(idx);
            report_visual_result(res, state, ui);
        }
        CommandId::IsolatePart => {
            let Some(pid) = require_selected_part_id(state, ui) else {
                return;
            };
            let msg = state.borrow_mut().toggle_isolate_part(pid);
            let _ = ui.toasts.info(msg);
            ui.bump_scene();
        }
        CommandId::FocusSelectedPart => {
            let Some(pid) = require_selected_part_id(state, ui) else {
                return;
            };
            state.borrow_mut().focus_part(pid);
            ui.bump_scene();
        }
        CommandId::ToggleMoveGizmo => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::Translate);
            ui.bump_scene();
        }
        CommandId::ToggleRotateGizmo => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::Rotate);
            ui.bump_scene();
        }
        CommandId::ToggleSculptMode => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::Sculpt);
            ui.bump_scene();
        }
        CommandId::ToggleDrawMode => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::Draw);
            ui.bump_scene();
        }
        CommandId::ToggleShapeFillMode => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::ShapeFill);
            ui.bump_scene();
        }
        CommandId::ToggleBoxSelectMode => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .set_transform_gizmo_mode(TransformGizmoMode::BoxSelect);
            ui.bump_scene();
        }
        CommandId::StartEmptyFreehandCanvas => {
            ui.start_empty_freehand_canvas(state);
        }
        CommandId::ToggleSimpleMode => {
            let next = if ui.workspace_profile.get_untracked().is_simple() {
                WorkspaceProfile::Full
            } else {
                WorkspaceProfile::Simple
            };
            ui.set_workspace_profile(next, state);
        }
        CommandId::ToggleRadialToolWheel => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            ui.toggle_radial_wheel(None);
        }
        CommandId::AddCameraRailKeyframe => {
            let name = state.borrow_mut().add_camera_rail_keyframe(None);
            ui.studio_motion_select.selected_signal().set(Some(1));
            let _ = ui.toasts.success(format!(
                "Added camera rail keyframe '{name}' (open F9 to edit or render)."
            ));
            ui.bump_scene();
        }
        CommandId::ToggleCameraRailPreview => {
            let ready = state.borrow().camera_rail.is_ready();
            if !ready {
                let _ = ui.toasts.info(
                    "Add at least 2 camera rail keyframes first (via F9 or Command Palette).",
                );
            } else {
                let started = state.borrow_mut().toggle_camera_rail_preview();
                if started {
                    ui.studio_rail_preview_u.set(0.0);
                    let _ = ui.toasts.info("Playing live camera rail preview…");
                }
                ui.bump_scene();
                ui.bump_hud();
            }
        }
        CommandId::OpenSelectionQuery => {
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            state
                .borrow_mut()
                .activate_transform_gizmo_mode(TransformGizmoMode::BoxSelect);
            ui.selection_query_focus_rev
                .set(ui.selection_query_focus_rev.get_untracked().wrapping_add(1));
            ui.bump_scene();
            ui.bump_hud();
        }
        CommandId::GrowSelectionByBond => {
            let n = state.borrow_mut().grow_active_selection_bonds(1);
            if n == 0 {
                let _ = ui.toasts.info("Select at least one atom first.");
            } else {
                let _ = ui
                    .toasts
                    .info(format!("Expanded selection to {n} atom(s)."));
                ui.bump_scene();
            }
        }
        CommandId::ExpandSelectionToMolecules => {
            let n = state.borrow_mut().expand_active_selection_molecules();
            if n == 0 {
                let _ = ui.toasts.info("Select at least one atom first.");
            } else {
                let _ = ui
                    .toasts
                    .info(format!("Selected connected molecule(s) ({n} atoms)."));
                ui.bump_scene();
            }
        }
        CommandId::InvertAtomSelection => {
            let n = state.borrow_mut().invert_active_selection();
            let _ = ui.toasts.info(format!("Inverted selection ({n} atoms)."));
            ui.bump_scene();
        }
        CommandId::FrameAtomSelection => {
            if state.borrow_mut().frame_active_selection() {
                ui.bump_scene();
            } else {
                let _ = ui.toasts.info("Select at least one atom to frame.");
            }
        }
        CommandId::OpenUnitCellEditor => {
            ui.open_unit_cell_dialog(state);
        }
        CommandId::SettleLocalPatch => {
            let atoms = {
                let st = state.borrow();
                if !st.batch_selected_atoms.is_empty() {
                    st.batch_selected_atoms.clone()
                } else if !st.caliper_atoms.is_empty() {
                    st.caliper_atoms.clone()
                } else if let Some(idx) = st.view.selected_atom {
                    vec![idx]
                } else {
                    Vec::new()
                }
            };
            if atoms.is_empty() {
                let _ = ui
                    .toasts
                    .info("Click an atom in the 3D viewport first to settle its local patch.");
            } else {
                match state.borrow_mut().settle_selected_local_patch(&atoms) {
                    Ok(msg) => {
                        let _ = ui.toasts.success(msg);
                        ui.bump_scene();
                    }
                    Err(err) => {
                        let _ = ui.toasts.error(err);
                    }
                }
            }
        }
        CommandId::GraftAdamantane => {
            graft_palette_motif(eutactic_core::NanomechMotif::AdamantaneCage, state, ui);
        }
        CommandId::GraftDcb6GeTooltip => {
            graft_palette_motif(eutactic_core::NanomechMotif::Dcb6GeTooltip, state, ui);
        }
        CommandId::ExportSelectedPartMmp => {
            export_selected_part_cmd(false, state, ui);
        }
        CommandId::ExportSelectedPartMol2 => {
            export_selected_part_cmd(true, state, ui);
        }
        CommandId::FluorinateInnerBore => {
            let Some(idx) = require_selected_part_idx(state, ui) else {
                return;
            };
            let res = state.borrow_mut().visual_add_passivation_region(
                idx,
                VisualSurfaceZone::InnerBoreRaceway { radius_a: 12.5 },
                RecipePassivantKind::Fluorine,
            );
            report_visual_result(res, state, ui);
        }
        CommandId::DopeSiliconTensionBand => {
            let Some(idx) = require_selected_part_idx(state, ui) else {
                return;
            };
            let res = state.borrow_mut().visual_add_substitution(
                idx,
                VisualSurfaceZone::OuterRimBand {
                    inner_radius_a: 14.5,
                },
                VisualDopingPreset::SiliconTensionBand,
            );
            report_visual_result(res, state, ui);
        }
        CommandId::LinkConcentricClearance => {
            let Some(idx) = require_selected_part_idx(state, ui) else {
                return;
            };
            let partner = if idx == 0 { 1 } else { 0 };
            let res = state
                .borrow_mut()
                .visual_link_concentric_clearance(idx, partner, 3.4);
            report_visual_result(res, state, ui);
        }
        CommandId::ScaleUp125 => {
            let res = state.borrow_mut().visual_scale_assembly(1.25);
            report_visual_result(res, state, ui);
        }
        CommandId::ScaleDown075 => {
            let res = state.borrow_mut().visual_scale_assembly(0.75);
            report_visual_result(res, state, ui);
        }
        CommandId::OpenSurfaceChemistry => {
            if ui.workspace_profile.get_untracked().is_simple() {
                ui.set_workspace_profile(WorkspaceProfile::Full, state);
            }
            ui.sec_chemistry_open.set(true);
            ui.sync_chemistry_preview(state);
            ui.bump_scene();
        }
        CommandId::RelaxFire => {
            let mut st = state.borrow_mut();
            if st.assembly.atoms.is_empty() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Add atoms before running geometry relaxation.");
            } else if st.worker.is_busy() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Wait for the active background task to finish before running Relax.");
            } else {
                st.request_relax();
                drop(st);
                ui.bump_scene();
            }
        }
        CommandId::ThermalMd300K => {
            let mut st = state.borrow_mut();
            if st.assembly.atoms.is_empty() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Add atoms before running 300 K thermal dynamics.");
            } else if st.worker.is_busy() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Wait for the active background task to finish before running 300 K MD.");
            } else {
                st.request_thermal_md();
                drop(st);
                ui.bump_scene();
            }
        }
        CommandId::DrivenFullAtomMd => {
            let mut st = state.borrow_mut();
            if st.assembly.atoms.is_empty() {
                drop(st);
                let _ = ui
                    .toasts
                    .info("Add atoms before running driven full-atom dynamics.");
            } else if st.worker.is_busy() {
                drop(st);
                let _ = ui.toasts.info(
                    "Wait for the active background task to finish before running Driven MD.",
                );
            } else {
                st.request_driven_md();
                drop(st);
                ui.bump_scene();
            }
        }
        CommandId::ToggleDrcDrawer => {
            if ui.workspace_profile.get_untracked().is_simple() {
                ui.set_workspace_profile(WorkspaceProfile::Full, state);
            }
            let next = !ui.drawer_open.get_untracked()
                || ui.workbench_mode.get_untracked() != WorkbenchMode::Design;
            if next {
                ui.set_workbench_mode(WorkbenchMode::Design, state);
                ui.drawer_tab.set(0);
            }
            ui.drawer_open.set(next);
        }
        CommandId::LensElementCpk => set_lens(ViewportLens::ElementCpk, state, ui),
        CommandId::LensClearanceMap => set_lens(ViewportLens::ClearanceMap, state, ui),
        CommandId::LensAtomicDrc => set_lens(ViewportLens::AtomicDrc, state, ui),
        CommandId::LensStrainEnergy => set_lens(ViewportLens::StrainEnergy, state, ui),
        CommandId::LensRelaxedDrift => set_lens(ViewportLens::RelaxedDrift, state, ui),
        CommandId::ToggleCutaways => {
            ui.sec_cutaway_open
                .set(!ui.sec_cutaway_open.get_untracked());
        }
        CommandId::ExportModal => ui.open_export_dialog(state),
        CommandId::ToggleStudioShadows => {
            {
                let mut st = state.borrow_mut();
                st.view.studio_shadows = !st.view.studio_shadows;
                st.gpu_dirty = true;
            }
            ui.bump_scene();
        }
        CommandId::ToggleLivePathTrace => {
            {
                let mut st = state.borrow_mut();
                st.view.live_pathtrace = !st.view.live_pathtrace;
                st.gpu_dirty = true;
            }
            ui.bump_scene();
        }
        CommandId::TogglePathTraceDenoiser => {
            let next = {
                let mut st = state.borrow_mut();
                let next = !st.preferences.pathtrace_denoiser;
                st.preferences.pathtrace_denoiser = next;
                st.view.pathtrace_denoiser = if next && cfg!(feature = "bundled-denoiser") {
                    crate::pathtracer_denoiser::DenoiserMode::Neural
                } else {
                    crate::pathtracer_denoiser::DenoiserMode::Off
                };
                st.save_preferences_if_enabled();
                st.gpu_dirty = true;
                next
            };
            ui.studio_denoise_toggle.set(next);
            ui.prefs_denoise_toggle.set(next);
            ui.bump_scene();
        }
        CommandId::CycleCavityAoMode => {
            let next = {
                let mut st = state.borrow_mut();
                let cur = st.view.cavity_ao;
                let cand = match cur {
                    crate::cavity_ao::CavityAoMode::Neural => {
                        crate::cavity_ao::CavityAoMode::ClassicCpu
                    }
                    crate::cavity_ao::CavityAoMode::ClassicCpu => {
                        crate::cavity_ao::CavityAoMode::Off
                    }
                    crate::cavity_ao::CavityAoMode::Off => crate::cavity_ao::CavityAoMode::Neural
                        .effective(cfg!(feature = "bundled-cavity-ao")),
                };
                st.view.cavity_ao = cand;
                st.preferences.cavity_ao_mode = cand;
                st.save_preferences_if_enabled();
                st.gpu_dirty = true;
                cand
            };
            ui.prefs_cavity_ao_select
                .selected_signal()
                .set(Some(next.index()));
            let _ = ui
                .toasts
                .info(format!("Cavity shading: {}", next.display_name()));
            ui.bump_scene();
        }
        CommandId::CycleElementPalette => {
            let next = state.borrow().view.element_palette.cycle();
            ui.set_element_palette(next, state);
            let _ = ui
                .toasts
                .info(format!("Element palette: {}", next.display_name()));
        }
        CommandId::SetElementPalette(pal) => {
            ui.set_element_palette(pal, state);
            let _ = ui
                .toasts
                .info(format!("Element palette: {}", pal.display_name()));
        }
        CommandId::CyclePolarChargeMode => {
            let next = {
                let mut st = state.borrow_mut();
                let cand = match st.polar_charge_mode {
                    eutactic_phys::PartialChargeMode::Neural => {
                        eutactic_phys::PartialChargeMode::Gasteiger
                    }
                    eutactic_phys::PartialChargeMode::Gasteiger => {
                        eutactic_phys::PartialChargeMode::Off
                    }
                    eutactic_phys::PartialChargeMode::Off => {
                        eutactic_phys::PartialChargeMode::Neural
                            .effective(eutactic_phys::PolarChargeModel::bundled_v1().is_some())
                    }
                };
                st.set_polar_charge_mode(cand);
                cand
            };
            ui.prefs_polar_charge_select
                .selected_signal()
                .set(Some(next.index()));
            ui.inspector_polar_charge_select
                .selected_signal()
                .set(Some(next.index()));
            let _ = ui
                .toasts
                .info(format!("Polar surface charges: {}", next.display_name()));
            ui.bump_scene();
        }
        CommandId::ToggleChemicalYieldPredictor => {
            let next = {
                let mut st = state.borrow_mut();
                let cand = if st.dfm_config.yield_mode.is_enabled() {
                    eutactic_core::ChemicalYieldMode::Off
                } else {
                    eutactic_core::ChemicalYieldMode::Neural
                };
                st.set_chemical_yield_mode(cand);
                cand
            };
            ui.prefs_yield_mode_select
                .selected_signal()
                .set(Some(next.index()));
            let _ = ui
                .toasts
                .info(format!("Chemical yield predictor: {}", next.display_name()));
            ui.bump_scene();
        }
        CommandId::OpenStudioCapture => ui.open_studio_capture_dialog(state),
        CommandId::QuickPathTracedStill => {
            ui.studio_mode_select.selected_signal().set(Some(0));
            crate::studio_dialog::trigger_still_capture(state, ui);
        }
        CommandId::CompareRelaxed => ui.compare_relaxed_structure_via_dialog(state),
        CommandId::SaveProject => ui.save_project_via_dialog(state),
        CommandId::SnapPartTo034Nm => {
            let Some(pid) = require_selected_part_id(state, ui) else {
                return;
            };
            let res = state.borrow_mut().visual_snap_part_to_clearance(pid, 3.4);
            report_visual_result(res, state, ui);
        }
        CommandId::OpenDesignSweep => {
            if ui.workspace_profile.get_untracked().is_simple() {
                ui.set_workspace_profile(WorkspaceProfile::Full, state);
            }
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            ui.drawer_open.set(true);
            ui.drawer_tab.set(6);
            if ui.drawer_height.get_untracked() < 260.0 {
                ui.drawer_height.set(280.0);
            }
        }
        CommandId::ToggleGuidedPlaybook => {
            ui.playbook_open.set(!ui.playbook_open.get_untracked());
        }
        CommandId::SubtractCrystalPart => {
            let Some(pid) = require_selected_part_idx(state, ui) else {
                return;
            };
            let other_idx = {
                let st = state.borrow();
                st.active_recipe.as_ref().and_then(|rec| {
                    rec.parts.iter().enumerate().find_map(|(i, p)| {
                        (i != pid
                            && matches!(p.geometry, eutactic_cad::RecipeGeometry::Crystal { .. }))
                        .then_some(i)
                    })
                })
            };
            if let Some(cut_idx) = other_idx {
                let res = state
                    .borrow_mut()
                    .visual_subtract_crystal_parts(pid, cut_idx);
                report_visual_result(res, state, ui);
            } else {
                let _ = ui.toasts.error(
                    "Add a second crystal part (e.g. Structural Block) to carve out of the selected part.",
                );
            }
        }
        CommandId::SetRecipeHeroCamera => {
            let res = state.borrow_mut().capture_hero_camera_to_recipe();
            report_visual_result(res, state, ui);
        }
        CommandId::PlayPauseSimulation => {
            if !ui.toggle_playback_space(state) {
                let _ = ui
                    .toasts
                    .info("Switch to Simulate, Factory, or record a Trajectory to play.");
            }
        }
        CommandId::SwitchModeDesign => ui.set_workbench_mode(WorkbenchMode::Design, state),
        CommandId::SwitchModePlace => ui.set_workbench_mode(WorkbenchMode::Place, state),
        CommandId::SwitchModeSimulate => ui.set_workbench_mode(WorkbenchMode::Simulate, state),
        CommandId::SwitchModeFactory => ui.set_workbench_mode(WorkbenchMode::Factory, state),
        CommandId::UndoEdit => {
            let _ = ui.undo_and_sync(state);
        }
        CommandId::RedoEdit => {
            let _ = ui.redo_and_sync(state);
        }
        CommandId::FitCamera => ui.fit_camera(state),
        CommandId::ClearSelection => {
            {
                let mut st = state.borrow_mut();
                st.select_atom_for_caliper(None, false);
                st.batch_selected_atoms.clear();
                st.deselect_part();
            }
            ui.bump_scene();
        }
        CommandId::ToggleTheme => ui.toggle_theme(state),
        CommandId::IncreaseUiSize => ui.increase_ui_size(state),
        CommandId::DecreaseUiSize => ui.decrease_ui_size(state),
        CommandId::ResetUiSize => ui.reset_ui_size(state),
        CommandId::SetUiSizeCompact => ui.set_ui_size(SizePreset::Compact, state),
        CommandId::SetUiSizeDefault => ui.set_ui_size(SizePreset::Default, state),
        CommandId::SetUiSizeLarge => ui.set_ui_size(SizePreset::Large, state),
        CommandId::SetUiSizeExtraLarge => ui.set_ui_size(SizePreset::ExtraLarge, state),
        CommandId::OpenPreferences => ui.open_preferences_dialog(state),
        CommandId::OpenShortcuts => ui.shortcuts.open(&ui.shortcuts_open),
    }
}

fn require_selected_part_id(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> Option<u16> {
    let st = state.borrow();
    if let Some(pid) = st.selected_part {
        return Some(pid);
    }
    if st.assembly.parts.len() == 1 {
        return Some(st.assembly.parts[0].id);
    }
    drop(st);
    let _ = ui
        .toasts
        .info("Select a part in the Assembly list or 3D viewport first.");
    None
}

fn require_selected_part_idx(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<usize> {
    require_selected_part_id(state, ui).map(usize::from)
}

fn graft_palette_motif(
    motif: eutactic_core::NanomechMotif,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let target = {
        let st = state.borrow();
        st.view
            .selected_atom
            .or_else(|| st.caliper_atoms.first().copied())
            .or_else(|| st.batch_selected_atoms.first().copied())
    };
    let Some(atom_idx) = target else {
        let _ = ui
            .toasts
            .info("Click a surface atom in the 3D viewport first to graft a motif.");
        return;
    };
    match state
        .borrow_mut()
        .graft_motif_and_settle(atom_idx, motif, 0.0, true)
    {
        Ok(msg) => {
            let _ = ui.toasts.success(msg);
            ui.bump_scene();
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
}

fn export_selected_part_cmd(as_mol2: bool, state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    let extracted = state.borrow().extract_selected_part();
    match extracted {
        Ok((part_asm, slug)) => {
            let n_atoms = part_asm.atoms.len();
            let ui_cb = ui.clone();
            let on_result = move |res: Result<Option<String>, String>| match res {
                Ok(Some(dest)) => {
                    let _ = ui_cb
                        .toasts
                        .success(format!("Exported part ({n_atoms} atoms) to {dest}."));
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = ui_cb.toasts.error(err);
                }
            };
            if as_mol2 {
                crate::platform_io::save_mol2_file(part_asm, &format!("{slug}.mol2"), on_result);
            } else {
                crate::platform_io::save_mmp_file(part_asm, &format!("{slug}.mmp"), on_result);
            }
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
}

fn create_template_cmd(
    template: NewMachineTemplate,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    let res = state.borrow_mut().create_new_machine(template, None);
    match res {
        Ok((name, toml)) => {
            ui.preset_select.selected_signal().set(None);
            ui.sync_recipe_editor_text(&toml);
            if let Some(ref rec) = state.borrow().active_recipe {
                ui.sync_recipe_param_inputs(rec);
            }
            ui.sync_selected_part_inputs(&state.borrow());
            ui.set_workbench_mode(WorkbenchMode::Design, state);
            let _ = ui.toasts.success(format!("Created '{name}'"));
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
    ui.bump_scene();
}

fn report_visual_result(
    res: Result<(String, String), String>,
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) {
    match res {
        Ok((desc, toml)) => {
            if !toml.is_empty() {
                ui.preset_select.selected_signal().set(None);
                ui.sync_recipe_editor_text(&toml);
                if let Some(ref rec) = state.borrow().active_recipe {
                    ui.sync_recipe_param_inputs(rec);
                }
            }
            ui.sync_selected_part_inputs(&state.borrow());
            let _ = ui.toasts.success(desc);
        }
        Err(err) => {
            let _ = ui.toasts.error(err);
        }
    }
    ui.bump_scene();
}

fn set_lens(lens: ViewportLens, state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) {
    {
        let mut st = state.borrow_mut();
        st.view.lens = lens;
        st.gpu_dirty = true;
    }
    ui.lens_select.selected_signal().set(Some(lens as usize));
    ui.bump_scene();
}

/// Builds the Command Palette modal overlay when `ui.cmd_palette_open` is `true`.
pub fn build_command_palette_modal(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
) -> Option<View> {
    if !ui.cmd_palette_open.get() {
        return None;
    }
    let modal = Modal::new(&ui.cmd_palette_open)
        .key("command-palette-modal")
        .dismiss_on_escape(true)
        .dismiss_on_outside(true)
        .on_cancel(clone!([ui], move || {
            ui.cmd_palette_open.set(false);
        }))
        .content(clone!([state, ui], move || {
            build_command_palette_shell(&state, &ui)
        }))
        .build();
    Some(modal)
}

/// Builds the inner Command Palette panel (exposed directly for headless layout tests).
pub fn build_command_palette_shell(state: &Rc<RefCell<WorkbenchState>>, ui: &WorkbenchUi) -> View {
    let tc = ThemeContext::current_theme().colors().clone();
    let _actions_rev = ui.actions.revision().get();
    let query = ui.cmd_palette_query.get();
    let matches = filter_palette_commands(&query);
    let sel_idx = ui
        .cmd_palette_idx
        .get()
        .min(matches.len().saturating_sub(1));

    let match_ids: Vec<CommandId> = matches.iter().map(|c| c.id).collect();
    let match_len = matches.len();

    let search_bar = hstack([
        icon(icons::SEARCH)
            .size(crate::theme::scaled_px(16.0))
            .color(tc.text_secondary)
            .build()
            .no_shrink(),
        text_input(&ui.cmd_palette_query)
            .label("Search commands")
            .placeholder("Type a command or goal (e.g. teflon, weld, isolate, samson, drift)…")
            .request_focus()
            .consume_vertical_arrows(false)
            .on_change(clone!([ui], move |_| {
                ui.cmd_palette_idx.set(0);
                ui.cmd_palette_scroll
                    .scroll_signal()
                    .update(|s| s.scroll_to(0.0, false));
            }))
            .build()
            .key("cmd-palette-search-input")
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        badge("Esc").build().no_shrink(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
    .build()
    .fill_width();

    let list_body = with_control_size(ControlSize::Small, || {
        let mut rows: Vec<View> = Vec::with_capacity(matches.len().max(1));
        if matches.is_empty() {
            rows.push(
                label("No matching commands. Try 'passivate', 'gear', 'samson', 'relax', or 'isolate'.")
                    .body()
                    .secondary()
                    .build()
                    .with_style(|s| s.padding(Space::Md)),
            );
        } else {
            for (idx, cmd) in matches.iter().enumerate() {
                let is_sel = idx == sel_idx;
                let cmd_id = cmd.id;
                let row_bg = if is_sel {
                    tc.primary.with_alpha(0.16)
                } else {
                    tc.surface
                };
                let mut right_badges: Vec<View> = vec![badge(cmd.category).build().no_shrink()];
                let live_shortcut =
                    command_action_id(cmd.id).and_then(|aid| ui.actions.shortcut_display(aid));
                if let Some(sc_text) = live_shortcut {
                    right_badges.push(label(sc_text).caption().secondary().build().no_shrink());
                }
                let inner = hstack([
                    vstack([
                        label(cmd.title).body().build(),
                        label(cmd.subtitle).caption().secondary().build(),
                    ])
                    .gap(Space::Px(2.0))
                    .build()
                    .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
                    hstack(right_badges)
                        .gap(Space::Xs)
                        .align(AlignItems::Center)
                        .build()
                        .no_shrink(),
                ])
                .gap(Space::Sm)
                .align(AlignItems::Center)
                .padding_edges(Space::Sm, Space::Md, Space::Sm, Space::Md)
                .build()
                .fill_width()
                .with_style(move |s| {
                    s.background(row_bg)
                        .corner_radius(Radius::Sm)
                        .min_height(44.0)
                });

                rows.push(
                    interactive_surface(inner)
                        .key(format!("cmd-palette-row-{idx}"))
                        .role(Role::ListItem)
                        .label(format!("{} — {}", cmd.title, cmd.subtitle))
                        .selected(is_sel)
                        .on_click(clone!([state, ui], move || {
                            execute_palette_command(cmd_id, &state, &ui);
                        }))
                        .build()
                        .a11y_in_set(idx, match_len)
                        .fill_width(),
                );
            }
        }
        let content = vstack(rows)
            .gap(Space::Px(2.0))
            .align(AlignItems::Stretch)
            .padding(Space::Xs)
            .build()
            .role(Role::List)
            .label("Matching commands")
            .a11y_set_size(match_len)
            .fill_width();
        scroll_view(content)
            .controller(&ui.cmd_palette_scroll)
            .key_prefix("cmd-palette-scroll")
            .fill()
            .build()
    });

    let footer = hstack([
        label(format!("{} commands", matches.len()))
            .caption()
            .tertiary()
            .build()
            .role(Role::Status)
            .live(lumina::Live::Polite)
            .with_style(|s| s.flex_grow(1.0).min_width(0.0)),
        label("↑↓ navigate · Enter run · Esc close")
            .caption()
            .tertiary()
            .build()
            .no_shrink(),
    ])
    .gap(Space::Sm)
    .align(AlignItems::Center)
    .padding_edges(Space::Xs, Space::Md, Space::Xs, Space::Md)
    .build()
    .fill_width();

    let (pal_w, pal_h) = crate::theme::clamped_dialog_size(560.0, 440.0, 720.0, 560.0);
    let density = ThemeContext::current_theme().density().scale.max(0.5);
    let scaled_w = (pal_w * density).round();
    let scaled_h = (pal_h * density).round();

    vstack([
        search_bar,
        divider().build(),
        View::new()
            .with_style(|s| {
                s.column()
                    .align(AlignItems::Stretch)
                    .flex_grow(1.0)
                    .min_width(0.0)
                    .min_height(0.0)
                    .overflow(Overflow::Hidden)
            })
            .fill_width()
            .child(list_body),
        divider().build(),
        footer,
    ])
    .gap(Space::Px(0.0))
    .align(AlignItems::Stretch)
    .build()
    .key("command-palette-shell")
    .role(Role::Dialog)
    .label("Command Palette")
    .with_style(move |s| {
        s.width(scaled_w)
            .height(scaled_h)
            .background(tc.surface)
            .border(1.0, tc.border)
            .corner_radius(Radius::Md)
            .overflow(Overflow::Hidden)
    })
    .on_key_down(clone!([state, ui, match_ids], move |e: &KeyEvent| {
        let Some(key) = e.key() else {
            return EventResult::Propagate;
        };
        match key {
            Key::Down => {
                if match_len > 0 {
                    let cur = ui.cmd_palette_idx.get_untracked();
                    let next = (cur + 1).min(match_len - 1);
                    ui.cmd_palette_idx.set(next);
                    ui.cmd_palette_scroll.scroll_signal().update(|s| {
                        let vh = s.viewport_height().max(320.0);
                        s.scroll_to_item(next, 52.0, vh);
                    });
                }
                EventResult::Consume
            }
            Key::Up => {
                let cur = ui.cmd_palette_idx.get_untracked();
                let next = cur.saturating_sub(1);
                ui.cmd_palette_idx.set(next);
                ui.cmd_palette_scroll.scroll_signal().update(|s| {
                    let vh = s.viewport_height().max(320.0);
                    s.scroll_to_item(next, 52.0, vh);
                });
                EventResult::Consume
            }
            Key::Enter => {
                let cur = ui.cmd_palette_idx.get_untracked();
                if let Some(&cid) = match_ids.get(cur) {
                    execute_palette_command(cid, &state, &ui);
                }
                EventResult::Consume
            }
            Key::Escape => {
                ui.cmd_palette_open.set(false);
                EventResult::Consume
            }
            _ => EventResult::Propagate,
        }
    }))
}

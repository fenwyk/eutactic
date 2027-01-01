//! Atomic elements, packed covalent bonds, flags, and the 64-byte cache-line-locked [`Atom`].

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Maximum addressable atom index inside a packed [`InlineBond`] (28 bits: 268,435,455 atoms).
pub const MAX_ATOM_INDEX: u32 = (1 << 28) - 1;

/// Curated chemical element color palette for the 3D atomic viewport and studio renders.
///
/// Every palette stores sRGB `[0, 1]` display values; both the analytical ray-impostor shader
/// (`impostors.wgsl`) and the progressive studio path tracer (`pathtracer.wgsl`) convert these
/// values to linear light before shading and ACES Filmic tonemapping so interactive and
/// path-traced views share identical hue and saturation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementPalette {
    /// Studio-tuned CPK palette calibrated for Eutactic's Lattice dark/light optical bench.
    #[default]
    EutacticStudio,
    /// Classic Jmol CPK palette familiar to Avogadro, PyMOL, ChimeraX, and VMD users.
    JmolCpk,
    /// High-contrast diamondoid palette inspired by MSEP.one (deep indigo C, warm gold H).
    MsepHighContrast,
    /// PubChem 3D viewer palette (dark charcoal C, crisp white H, bold primary heteroatoms).
    PubChem,
    /// Okabe-Ito colorblind-safe palette eliminating red-green O/F/Cl/Si ambiguity.
    ColorblindSafe,
}

impl ElementPalette {
    /// All built-in palettes in UI selector order.
    pub const ALL: [Self; 5] = [
        Self::EutacticStudio,
        Self::JmolCpk,
        Self::MsepHighContrast,
        Self::PubChem,
        Self::ColorblindSafe,
    ];

    /// Dropdown labels matching [`Self::ALL`] index order.
    pub const LABELS: &'static [&'static str] = &[
        "Eutactic Studio (Default)",
        "Jmol / Classic CPK",
        "High-Contrast (MSEP)",
        "PubChem",
        "Colorblind-Safe (Okabe-Ito)",
    ];

    /// Dropdown / menu index corresponding to this palette.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::EutacticStudio => 0,
            Self::JmolCpk => 1,
            Self::MsepHighContrast => 2,
            Self::PubChem => 3,
            Self::ColorblindSafe => 4,
        }
    }

    /// Reconstructs an [`ElementPalette`] from a UI dropdown index.
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::JmolCpk,
            2 => Self::MsepHighContrast,
            3 => Self::PubChem,
            4 => Self::ColorblindSafe,
            _ => Self::EutacticStudio,
        }
    }

    /// Advances to the next palette in UI order, wrapping back to [`Self::EutacticStudio`].
    #[must_use]
    pub const fn cycle(self) -> Self {
        match self {
            Self::EutacticStudio => Self::JmolCpk,
            Self::JmolCpk => Self::MsepHighContrast,
            Self::MsepHighContrast => Self::PubChem,
            Self::PubChem => Self::ColorblindSafe,
            Self::ColorblindSafe => Self::EutacticStudio,
        }
    }

    /// Plain-language display label for menus, command palette, and toasts.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::EutacticStudio => "Eutactic Studio",
            Self::JmolCpk => "Jmol / Classic CPK",
            Self::MsepHighContrast => "High-Contrast (MSEP)",
            Self::PubChem => "PubChem",
            Self::ColorblindSafe => "Colorblind-Safe (Okabe-Ito)",
        }
    }

    /// Short CLI slug accepted by `--palette`.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::EutacticStudio => "studio",
            Self::JmolCpk => "jmol",
            Self::MsepHighContrast => "msep",
            Self::PubChem => "pubchem",
            Self::ColorblindSafe => "colorblind",
        }
    }

    /// Parses a CLI `--palette` slug (case-insensitive).
    #[must_use]
    pub fn from_cli_slug(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "studio" | "eutactic" | "eutactic_studio" | "default" => Some(Self::EutacticStudio),
            "jmol" | "cpk" | "classic" | "jmol_cpk" => Some(Self::JmolCpk),
            "msep" | "msep_one" | "high_contrast" | "msep_high_contrast" => {
                Some(Self::MsepHighContrast)
            }
            "pubchem" | "pub_chem" => Some(Self::PubChem),
            "colorblind" | "colorblind_safe" | "okabe_ito" | "okabe" | "cb" => {
                Some(Self::ColorblindSafe)
            }
            _ => None,
        }
    }
}

/// Chemical element palette tailored for diamondoid nanomechanics and APM.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Element {
    /// Carbon (`C`, Z = 6).
    C = 6,
    /// Hydrogen (`H`, Z = 1).
    H = 1,
    /// Silicon (`Si`, Z = 14).
    Si = 14,
    /// Germanium (`Ge`, Z = 32).
    Ge = 32,
    /// Nitrogen (`N`, Z = 7).
    N = 7,
    /// Oxygen (`O`, Z = 8).
    O = 8,
    /// Fluorine (`F`, Z = 9).
    F = 9,
    /// Sulfur (`S`, Z = 16).
    S = 16,
    /// Phosphorus (`P`, Z = 15).
    P = 15,
    /// Aluminum (`Al`, Z = 13).
    Al = 13,
    /// Boron (`B`, Z = 5).
    B = 5,
    /// Chlorine (`Cl`, Z = 17).
    Cl = 17,
}

impl Element {
    /// Complete ordered nanomechanics element palette.
    pub const ALL: [Self; 12] = [
        Self::C,
        Self::H,
        Self::Si,
        Self::Ge,
        Self::N,
        Self::O,
        Self::F,
        Self::S,
        Self::P,
        Self::Al,
        Self::B,
        Self::Cl,
    ];

    /// Parses a chemical element symbol (case-insensitive, e.g. `"C"`, `"Si"`, `"ge"`).
    #[must_use]
    pub fn from_symbol(sym: &str) -> Option<Self> {
        let s = sym.trim();
        if s.eq_ignore_ascii_case("c") {
            Some(Self::C)
        } else if s.eq_ignore_ascii_case("h") {
            Some(Self::H)
        } else if s.eq_ignore_ascii_case("si") {
            Some(Self::Si)
        } else if s.eq_ignore_ascii_case("ge") {
            Some(Self::Ge)
        } else if s.eq_ignore_ascii_case("n") {
            Some(Self::N)
        } else if s.eq_ignore_ascii_case("o") {
            Some(Self::O)
        } else if s.eq_ignore_ascii_case("f") {
            Some(Self::F)
        } else if s.eq_ignore_ascii_case("s") {
            Some(Self::S)
        } else if s.eq_ignore_ascii_case("p") {
            Some(Self::P)
        } else if s.eq_ignore_ascii_case("al") {
            Some(Self::Al)
        } else if s.eq_ignore_ascii_case("b") {
            Some(Self::B)
        } else if s.eq_ignore_ascii_case("cl") {
            Some(Self::Cl)
        } else {
            None
        }
    }

    /// Maps an atomic number `Z` to a supported [`Element`].
    #[must_use]
    pub const fn from_atomic_number(z: u8) -> Option<Self> {
        match z {
            6 => Some(Self::C),
            1 => Some(Self::H),
            14 => Some(Self::Si),
            32 => Some(Self::Ge),
            7 => Some(Self::N),
            8 => Some(Self::O),
            9 => Some(Self::F),
            16 => Some(Self::S),
            15 => Some(Self::P),
            13 => Some(Self::Al),
            5 => Some(Self::B),
            17 => Some(Self::Cl),
            _ => None,
        }
    }

    /// Matches an atomic mass in `amu` to the nearest supported [`Element`] within `±1.2 amu`.
    #[must_use]
    pub fn from_mass_amu(mass: f64) -> Option<Self> {
        let mut best: Option<(Self, f64)> = None;
        for el in Self::ALL {
            let err = (el.mass_amu() - mass).abs();
            if err <= 1.2 && best.is_none_or(|(_, b_err)| err < b_err) {
                best = Some((el, err));
            }
        }
        best.map(|(el, _)| el)
    }

    /// Standard IUPAC element symbol.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::H => "H",
            Self::Si => "Si",
            Self::Ge => "Ge",
            Self::N => "N",
            Self::O => "O",
            Self::F => "F",
            Self::S => "S",
            Self::P => "P",
            Self::Al => "Al",
            Self::B => "B",
            Self::Cl => "Cl",
        }
    }

    /// Plain-language element name for UI inspectors and tooltips.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::C => "Carbon",
            Self::H => "Hydrogen",
            Self::Si => "Silicon",
            Self::Ge => "Germanium",
            Self::N => "Nitrogen",
            Self::O => "Oxygen",
            Self::F => "Fluorine",
            Self::S => "Sulfur",
            Self::P => "Phosphorus",
            Self::Al => "Aluminum",
            Self::B => "Boron",
            Self::Cl => "Chlorine",
        }
    }

    /// Atomic number (Z).
    #[must_use]
    pub const fn atomic_number(self) -> u8 {
        self as u8
    }

    /// Standard atomic mass in atomic mass units (u / Da).
    #[must_use]
    pub const fn mass_amu(self) -> f64 {
        match self {
            Self::C => 12.011,
            Self::H => 1.00794,
            Self::Si => 28.0855,
            Self::Ge => 72.63,
            Self::N => 14.0067,
            Self::O => 15.9994,
            Self::F => 18.9984,
            Self::S => 32.065,
            Self::P => 30.9738,
            Self::Al => 26.9815,
            Self::B => 10.811,
            Self::Cl => 35.453,
        }
    }

    /// Single-bond covalent radius in Ångströms (`Å`).
    #[must_use]
    pub const fn covalent_radius_angstrom(self) -> f64 {
        match self {
            Self::C => 0.77,
            Self::H => 0.31,
            Self::Si => 1.11,
            Self::Ge => 1.20,
            Self::N => 0.71,
            Self::O => 0.66,
            Self::F => 0.57,
            Self::S => 1.05,
            Self::P => 1.07,
            Self::Al => 1.21,
            Self::B => 0.84,
            Self::Cl => 0.99,
        }
    }

    /// Van der Waals radius in Ångströms (`Å`).
    #[must_use]
    pub const fn vdw_radius_angstrom(self) -> f64 {
        match self {
            Self::C => 1.70,
            Self::H => 1.20,
            Self::Si => 2.10,
            Self::Ge => 2.11,
            Self::N => 1.55,
            Self::O => 1.52,
            Self::F => 1.47,
            Self::S => 1.80,
            Self::P => 1.80,
            Self::Al => 1.84,
            Self::B => 1.92,
            Self::Cl => 1.75,
        }
    }

    /// Expected neutral covalent bond count for a given hybridization.
    #[must_use]
    pub const fn target_valence(self, hybridization: Hybridization) -> u8 {
        match (self, hybridization) {
            (Self::H | Self::F | Self::Cl, _) => 1,
            (Self::O | Self::S, _) => 2,
            (Self::N | Self::P | Self::B | Self::Al, _) => 3,
            (Self::C | Self::Si | Self::Ge, Hybridization::Sp2) => 3,
            (Self::C | Self::Si | Self::Ge, Hybridization::Sp) => 2,
            (Self::C | Self::Si | Self::Ge, _) => 4,
        }
    }

    /// Studio-tuned default CPK display color (`[r, g, b]` in sRGB `[0, 1]`).
    #[must_use]
    pub const fn cpk_rgb(self) -> [f32; 3] {
        self.palette_rgb(ElementPalette::EutacticStudio)
    }

    /// Display color (`[r, g, b]` in sRGB `[0, 1]`) for this element under `palette`.
    #[must_use]
    pub const fn palette_rgb(self, palette: ElementPalette) -> [f32; 3] {
        match palette {
            ElementPalette::EutacticStudio => match self {
                Self::C => [0.27, 0.29, 0.32],
                Self::H => [0.92, 0.91, 0.89],
                Self::Si => [0.80, 0.64, 0.48],
                Self::Ge => [0.40, 0.56, 0.56],
                Self::N => [0.22, 0.42, 0.86],
                Self::O => [0.84, 0.24, 0.22],
                Self::F => [0.32, 0.78, 0.46],
                Self::S => [0.88, 0.76, 0.24],
                Self::P => [0.92, 0.52, 0.16],
                Self::Al => [0.68, 0.66, 0.70],
                Self::B => [0.92, 0.64, 0.64],
                Self::Cl => [0.16, 0.80, 0.24],
            },
            ElementPalette::JmolCpk => match self {
                Self::C => [0.565, 0.565, 0.565],
                Self::H => [0.980, 0.980, 0.980],
                Self::Si => [0.941, 0.784, 0.627],
                Self::Ge => [0.400, 0.561, 0.561],
                Self::N => [0.188, 0.314, 0.973],
                Self::O => [0.960, 0.080, 0.080],
                Self::F => [0.565, 0.878, 0.314],
                Self::S => [0.960, 0.940, 0.188],
                Self::P => [0.980, 0.502, 0.040],
                Self::Al => [0.749, 0.651, 0.651],
                Self::B => [0.980, 0.710, 0.710],
                Self::Cl => [0.122, 0.920, 0.122],
            },
            ElementPalette::MsepHighContrast => match self {
                Self::C => [0.16, 0.09, 0.28],
                Self::H => [0.74, 0.64, 0.14],
                Self::Si => [0.64, 0.71, 0.72],
                Self::Ge => [0.38, 0.58, 0.62],
                Self::N => [0.12, 0.24, 0.84],
                Self::O => [0.76, 0.10, 0.08],
                Self::F => [0.84, 0.90, 0.34],
                Self::S => [0.95, 0.92, 0.12],
                Self::P => [0.95, 0.58, 0.06],
                Self::Al => [0.84, 0.74, 0.74],
                Self::B => [0.96, 0.76, 0.76],
                Self::Cl => [0.46, 0.88, 0.48],
            },
            ElementPalette::PubChem => match self {
                Self::C => [0.22, 0.22, 0.22],
                Self::H => [0.95, 0.95, 0.95],
                Self::Si => [0.85, 0.65, 0.45],
                Self::Ge => [0.40, 0.56, 0.56],
                Self::N => [0.20, 0.48, 0.92],
                Self::O => [0.92, 0.14, 0.14],
                Self::F => [0.48, 0.86, 0.28],
                Self::S => [0.92, 0.82, 0.18],
                Self::P => [0.96, 0.50, 0.10],
                Self::Al => [0.70, 0.68, 0.72],
                Self::B => [0.94, 0.66, 0.62],
                Self::Cl => [0.16, 0.84, 0.20],
            },
            ElementPalette::ColorblindSafe => match self {
                Self::C => [0.26, 0.28, 0.32],
                Self::H => [0.93, 0.93, 0.91],
                Self::Si => [0.90, 0.62, 0.00],
                Self::Ge => [0.80, 0.47, 0.65],
                Self::N => [0.00, 0.45, 0.70],
                Self::O => [0.84, 0.37, 0.00],
                Self::F => [0.34, 0.71, 0.91],
                Self::S => [0.94, 0.89, 0.26],
                Self::P => [0.65, 0.34, 0.16],
                Self::Al => [0.66, 0.69, 0.74],
                Self::B => [0.88, 0.66, 0.78],
                Self::Cl => [0.00, 0.62, 0.45],
            },
        }
    }

    /// Visual ball-and-stick display radius in Ångströms.
    #[must_use]
    pub const fn display_radius_angstrom(self) -> f32 {
        match self {
            Self::H => 0.34,
            Self::F | Self::O | Self::N => 0.46,
            Self::C | Self::B => 0.52,
            Self::Cl => 0.56,
            Self::Si | Self::Ge | Self::S | Self::P | Self::Al => 0.62,
        }
    }
}

/// Covalent hybridization / coordination class.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Hybridization {
    /// Tetrahedral `sp3` (diamond, silicon, alkanes; ideal angle `109.47°`).
    Sp3 = 0,
    /// Trigonal planar `sp2` (graphene, carbon nanotubes; ideal angle `120°`).
    Sp2 = 1,
    /// Linear `sp` (carbyne, alkynes; ideal angle `180°`).
    Sp = 2,
    /// Single-bond terminal atom (`H`, `F`, `Cl`).
    Terminal = 3,
    /// Not yet classified.
    Unassigned = 4,
}

impl Hybridization {
    /// Ideal bond angle in degrees for strain checks, or `None` for terminal/unassigned.
    #[must_use]
    pub const fn ideal_angle_deg(self) -> Option<f64> {
        match self {
            Self::Sp3 => Some(109.47122),
            Self::Sp2 => Some(120.0),
            Self::Sp => Some(180.0),
            Self::Terminal | Self::Unassigned => None,
        }
    }

    /// Plain-language label for UI inspectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Sp3 => "Tetrahedral (sp3)",
            Self::Sp2 => "Trigonal planar (sp2)",
            Self::Sp => "Linear (sp)",
            Self::Terminal => "Terminal",
            Self::Unassigned => "Unassigned",
        }
    }
}

/// Covalent bond order packed into the top 4 bits of [`InlineBond`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BondOrder {
    /// Standard single covalent bond.
    Single = 1,
    /// Double covalent bond.
    Double = 2,
    /// Triple covalent bond.
    Triple = 3,
    /// Delocalized aromatic / `sp2` conjugated bond (CNTs, graphene).
    Aromatic = 4,
    /// Surface-reconstructed bond (e.g., diamond `(100) 2×1` dimer).
    Reconstructed = 5,
}

impl BondOrder {
    #[must_use]
    const fn from_nibble(bits: u8) -> Self {
        match bits {
            2 => Self::Double,
            3 => Self::Triple,
            4 => Self::Aromatic,
            5 => Self::Reconstructed,
            _ => Self::Single,
        }
    }
}

/// Packed 4-byte covalent bond entry storing a 28-bit target atom index and 4-bit [`BondOrder`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InlineBond(u32);

impl InlineBond {
    /// Constructs a packed bond if `target <= MAX_ATOM_INDEX`.
    #[must_use]
    pub const fn new(target: u32, order: BondOrder) -> Option<Self> {
        if target > MAX_ATOM_INDEX {
            return None;
        }
        Some(Self((target & MAX_ATOM_INDEX) | ((order as u32) << 28)))
    }

    /// Target atom index within the owning assembly's atom vector.
    #[must_use]
    pub const fn target(self) -> usize {
        (self.0 & MAX_ATOM_INDEX) as usize
    }

    /// Covalent bond order.
    #[must_use]
    pub const fn order(self) -> BondOrder {
        BondOrder::from_nibble(((self.0 >> 28) & 0xF) as u8)
    }
}

/// Per-atom metadata bitflags stored in 2 bytes.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AtomFlags(u16);

impl AtomFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Atom is pinned / frozen during energy minimization and dynamics.
    pub const FROZEN: Self = Self(1 << 0);
    /// Atom was added by surface passivation (e.g. terminal `H` or `F`).
    pub const PASSIVANT: Self = Self(1 << 1);
    /// Atom participates in a surface reconstruction (e.g. `(100) 2×1` dimer).
    pub const RECONSTRUCTED: Self = Self(1 << 2);
    /// Atom lies on an exposed part surface.
    pub const SURFACE: Self = Self(1 << 3);
    /// Intentional bare radical / mechanosynthesis active site (exempt from `DanglingValence`).
    pub const ACTIVE_SITE: Self = Self(1 << 4);
    /// Atom inserted to bridge a detected concave corner/edge clash.
    pub const CONCAVE_BRIDGE: Self = Self(1 << 5);

    /// Returns `true` if all bits in `other` are set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the bitwise union of `self` and `other`.
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self` with all bits in `other` cleared.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }
}

/// Single atom in a covalent assembly, locked to a 64-byte CPU cache line on 64-bit targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom {
    /// Real-space coordinates in Ångströms (`Å`).
    pub pos: [f64; 3],
    /// Inline covalent bond list (4 bonds inline without heap allocation).
    pub bonds: SmallVec<[InlineBond; 4]>,
    /// Deterministic ID assigned before passivation so surface edits never scramble upstream IDs.
    pub stable_id: u32,
    /// Owning subassembly part index.
    pub part_id: u16,
    /// Metadata flags (frozen, passivant, reconstructed, active site, etc.).
    pub flags: AtomFlags,
    /// Optional region identifier for region-scoped passivation or boundary conditions.
    pub region_id: u16,
    /// Chemical element.
    pub element: Element,
    /// Covalent hybridization / coordination class.
    pub hybridization: Hybridization,
    /// Formal integer charge.
    pub formal_charge: i8,
    _reserved: [u8; 3],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<Atom>() == 64);
const _: () = assert!(std::mem::size_of::<Atom>() <= 64);

impl Atom {
    /// Creates a new unbonded atom with `AtomFlags::NONE`.
    #[must_use]
    pub fn new(
        pos: [f64; 3],
        element: Element,
        hybridization: Hybridization,
        part_id: u16,
        stable_id: u32,
    ) -> Self {
        Self {
            pos,
            bonds: SmallVec::new(),
            stable_id,
            part_id,
            flags: AtomFlags::NONE,
            region_id: 0,
            element,
            hybridization,
            formal_charge: 0,
            _reserved: [0; 3],
        }
    }

    /// Returns the atom's position as a `glam::DVec3`.
    #[must_use]
    pub const fn position(&self) -> glam::DVec3 {
        glam::DVec3::new(self.pos[0], self.pos[1], self.pos[2])
    }

    /// Returns `true` if `self` already holds a covalent bond to `target`.
    #[must_use]
    pub fn is_bonded_to(&self, target: usize) -> bool {
        self.bonds.iter().any(|b| b.target() == target)
    }

    /// Adds a bond to `target` if not already present. Returns `true` if inserted.
    pub fn add_bond(&mut self, target: usize, order: BondOrder) -> bool {
        if self.is_bonded_to(target) {
            return false;
        }
        let Ok(target_u32) = u32::try_from(target) else {
            return false;
        };
        let Some(bond) = InlineBond::new(target_u32, order) else {
            return false;
        };
        self.bonds.push(bond);
        true
    }

    /// Number of explicit covalent bonds attached to this atom.
    #[must_use]
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// Target covalent valence for this atom's element and hybridization.
    #[must_use]
    pub const fn target_valence(&self) -> usize {
        self.element.target_valence(self.hybridization) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atom_fits_in_single_cache_line() {
        assert!(std::mem::size_of::<Atom>() <= 64);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<Atom>(), 64);
    }

    #[test]
    fn inline_bond_round_trips_index_and_order() {
        let bond = InlineBond::new(12_345_678, BondOrder::Reconstructed).unwrap();
        assert_eq!(bond.target(), 12_345_678);
        assert_eq!(bond.order(), BondOrder::Reconstructed);
        assert!(InlineBond::new(MAX_ATOM_INDEX + 1, BondOrder::Single).is_none());
    }

    #[test]
    fn element_palettes_round_trip_and_stay_in_unit_srgb() {
        assert_eq!(ElementPalette::ALL.len(), ElementPalette::LABELS.len());
        for (idx, &pal) in ElementPalette::ALL.iter().enumerate() {
            assert_eq!(pal.index(), idx);
            assert_eq!(ElementPalette::from_index(idx), pal);
            assert_eq!(ElementPalette::from_cli_slug(pal.cli_slug()), Some(pal));
            for el in Element::ALL {
                let rgb = el.palette_rgb(pal);
                assert!(rgb.iter().all(|&c| (0.0..=1.0).contains(&c)));
            }
        }
        assert_eq!(
            Element::O.cpk_rgb(),
            Element::O.palette_rgb(ElementPalette::EutacticStudio)
        );
        // Colorblind-Safe separates O (vermilion) and F (sky blue) cleanly along the blue channel.
        let o_cb = Element::O.palette_rgb(ElementPalette::ColorblindSafe);
        let f_cb = Element::F.palette_rgb(ElementPalette::ColorblindSafe);
        assert!((f_cb[2] - o_cb[2]).abs() > 0.7);
    }
}

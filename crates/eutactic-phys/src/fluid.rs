//! Explicit 6-DOF working fluid & feedstock molecule simulator (`FluidEngine`).
//!
//! Models small working-fluid, atmospheric gas-separation, and mechanosynthetic feedstock molecules
//! (`Ne`, `Ar`, `H2`, `N2`, `O2`, `CO2`, `CH4`, `H2O`, `C2H2`, `C2H4`) as symplectic
//! 3-DOF / 5-DOF / 6-DOF rigid bodies packed into cavity volumes (`[[machine.fluid_zones]]`) with
//! Maxwell–Boltzmann velocities, interacting with both each other and all solid machine surface
//! atoms via `C¹`-smooth shifted-force Lennard-Jones 12-6 (plus Wolf/DSF electrostatics for polar
//! `H2O` and quadrupolar `CO2`), with exact Newton's 3rd Law reaction wrenches applied back onto
//! solid parts (pistons, rotors, passive check-valves) and live Clausius virial wall pressure
//! (`MPa`) & port throughput (`molecules/ns`) telemetry.

use eutactic_core::{Assembly, RigidTransform};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::atomic_contact::{PartSpatialState, PartWrench};
use crate::forcefield::lj_params_for_element;
use crate::multibody::{ANGSTROM_TO_M, EV_TO_J};
use crate::steric_bridge::AMU_TO_KG;
use crate::stewart_ik::BOLTZMANN_J_PER_K;

/// Pairwise cutoff radius (`Å`) for fluid–fluid and fluid–solid shifted-force LJ interactions.
pub const FLUID_CUTOFF_A: f64 = 6.5;

/// Conversion from `eV / Å` force to SI Newtons (`N`).
const EV_PER_A_TO_N: f64 = EV_TO_J / ANGSTROM_TO_M;

/// Coulomb constant `e² / (4π ε₀)` in `eV · Å / e²`.
const COULOMB_EV_A: f64 = 14.399_645_478_425_67;

/// Wolf/DSF screening parameter `α` in `Å⁻¹`.
const WOLF_ALPHA_INV_A: f64 = 0.22;

/// Maximum atomic interaction sites in a single rigid working-fluid molecule (`C2H4` has 6).
pub const MAX_FLUID_SITES: usize = 6;

/// Supported working-fluid and mechanosynthetic feedstock molecular species.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FluidSpecies {
    /// Monatomic Neon (`Ne`, `20.18 amu`, `σ = 2.78 Å`, `ε = 3.08 meV`).
    Ne,
    /// Monatomic Argon (`Ar`, `39.95 amu`, `σ = 3.405 Å`, `ε = 10.32 meV`).
    Ar,
    /// Diatomic Hydrogen (`H₂`, `2.016 amu`, `r_HH = 0.741 Å`).
    H2,
    /// Diatomic Nitrogen (`N₂`, `28.013 amu`, `r_NN = 1.098 Å`, TraPPE-LJ).
    #[serde(alias = "N2")]
    N2,
    /// Diatomic Oxygen (`O₂`, `31.998 amu`, `r_OO = 1.208 Å`, TraPPE-LJ).
    #[serde(alias = "O2")]
    O2,
    /// Linear Carbon Dioxide (`CO₂`, `44.009 amu`, `r_CO = 1.160 Å`, TraPPE 3-site quadrupole).
    #[serde(alias = "CO2")]
    Co2,
    /// Tetrahedral Methane (`CH₄`, `16.04 amu`, `r_CH = 1.09 Å`).
    #[serde(alias = "CH4")]
    Ch4,
    /// Polar TIP3P Water (`H₂O`, `18.02 amu`, `r_OH = 0.957 Å`, `104.5°`).
    #[serde(alias = "H2O")]
    H2o,
    /// Linear Acetylene (`C₂H₂`, `26.04 amu`, `H–C≡C–H` diamondoid feedstock).
    #[serde(alias = "C2H2")]
    C2h2,
    /// Planar Ethylene (`C₂H₄`, `28.05 amu`, `H₂C=CH₂` diamondoid feedstock).
    #[serde(alias = "C2H4")]
    C2h4,
}

impl FluidSpecies {
    /// Parses a species name (case-insensitive: `"ne"`, `"Ar"`, `"H2"`, `"N2"`, `"O2"`, `"CO2"`, `"CH4"`, `"H2O"`, `"C2H2"`, `"C2H4"`).
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ne" | "neon" => Some(Self::Ne),
            "ar" | "argon" => Some(Self::Ar),
            "h2" | "hydrogen" => Some(Self::H2),
            "n2" | "nitrogen" => Some(Self::N2),
            "o2" | "oxygen" => Some(Self::O2),
            "co2" | "carbon_dioxide" | "carbon-dioxide" => Some(Self::Co2),
            "ch4" | "methane" => Some(Self::Ch4),
            "h2o" | "water" => Some(Self::H2o),
            "c2h2" | "acetylene" => Some(Self::C2h2),
            "c2h4" | "ethylene" => Some(Self::C2h4),
            _ => None,
        }
    }

    /// Plain-language formula display label.
    #[must_use]
    pub const fn formula(self) -> &'static str {
        match self {
            Self::Ne => "Ne",
            Self::Ar => "Ar",
            Self::H2 => "H₂",
            Self::N2 => "N₂",
            Self::O2 => "O₂",
            Self::Co2 => "CO₂",
            Self::Ch4 => "CH₄",
            Self::H2o => "H₂O",
            Self::C2h2 => "C₂H₂",
            Self::C2h4 => "C₂H₄",
        }
    }

    /// Canonical TOML string identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ne => "ne",
            Self::Ar => "ar",
            Self::H2 => "h2",
            Self::N2 => "n2",
            Self::O2 => "o2",
            Self::Co2 => "co2",
            Self::Ch4 => "ch4",
            Self::H2o => "h2o",
            Self::C2h2 => "c2h2",
            Self::C2h4 => "c2h4",
        }
    }

    /// Characteristic steric packing radius (`Å`) used for overlap-free cavity initialization.
    #[must_use]
    pub const fn packing_radius_a(self) -> f64 {
        match self {
            Self::Ne => 1.55,
            Self::Ar => 1.85,
            Self::H2 => 1.45,
            Self::N2 => 2.05,
            Self::O2 => 2.00,
            Self::Co2 => 2.45,
            Self::Ch4 => 2.05,
            Self::H2o => 1.75,
            Self::C2h2 => 2.25,
            Self::C2h4 => 2.35,
        }
    }

    /// Returns static rigid-body site definitions `(local_pos_a, mass_amu, sigma_a, eps_ev, charge_e, vis_radius_a, rgb)`
    /// in the molecule's exact principal-axis center-of-mass frame.
    #[must_use]
    fn site_template(self) -> &'static [FluidSiteTemplate] {
        match self {
            Self::Ne => &SITES_NE,
            Self::Ar => &SITES_AR,
            Self::H2 => &SITES_H2,
            Self::N2 => &SITES_N2,
            Self::O2 => &SITES_O2,
            Self::Co2 => &SITES_CO2,
            Self::Ch4 => &SITES_CH4,
            Self::H2o => &SITES_H2O,
            Self::C2h2 => &SITES_C2H2,
            Self::C2h4 => &SITES_C2H4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FluidSiteTemplate {
    local_a: [f64; 3],
    mass_amu: f64,
    sigma_a: f64,
    eps_ev: f64,
    charge_e: f64,
    vis_radius_a: f32,
    rgb: [f32; 3],
}

const SITES_NE: [FluidSiteTemplate; 1] = [FluidSiteTemplate {
    local_a: [0.0, 0.0, 0.0],
    mass_amu: 20.1797,
    sigma_a: 2.78,
    eps_ev: 0.003_08,
    charge_e: 0.0,
    vis_radius_a: 1.54,
    rgb: [0.22, 0.84, 0.96],
}];

const SITES_AR: [FluidSiteTemplate; 1] = [FluidSiteTemplate {
    local_a: [0.0, 0.0, 0.0],
    mass_amu: 39.948,
    sigma_a: 3.405,
    eps_ev: 0.010_32,
    charge_e: 0.0,
    vis_radius_a: 1.88,
    rgb: [0.54, 0.64, 0.98],
}];

const SITES_H2: [FluidSiteTemplate; 2] = [
    FluidSiteTemplate {
        local_a: [-0.3705, 0.0, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.95, 1.0],
    },
    FluidSiteTemplate {
        local_a: [0.3705, 0.0, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.95, 1.0],
    },
];

// Diatomic Nitrogen N≡N (`r_NN = 1.098 Å`, TraPPE-LJ `σ = 3.31 Å`, `ε/k_B = 36.0 K`, along X).
const SITES_N2: [FluidSiteTemplate; 2] = [
    FluidSiteTemplate {
        local_a: [-0.549, 0.0, 0.0],
        mass_amu: 14.0067,
        sigma_a: 3.31,
        eps_ev: 0.003_102_24,
        charge_e: 0.0,
        vis_radius_a: 1.32,
        rgb: [0.26, 0.50, 0.94],
    },
    FluidSiteTemplate {
        local_a: [0.549, 0.0, 0.0],
        mass_amu: 14.0067,
        sigma_a: 3.31,
        eps_ev: 0.003_102_24,
        charge_e: 0.0,
        vis_radius_a: 1.32,
        rgb: [0.26, 0.50, 0.94],
    },
];

// Diatomic Oxygen O=O (`r_OO = 1.208 Å`, TraPPE-LJ `σ = 3.02 Å`, `ε/k_B = 49.0 K`, along X).
const SITES_O2: [FluidSiteTemplate; 2] = [
    FluidSiteTemplate {
        local_a: [-0.604, 0.0, 0.0],
        mass_amu: 15.999,
        sigma_a: 3.02,
        eps_ev: 0.004_222_49,
        charge_e: 0.0,
        vis_radius_a: 1.28,
        rgb: [0.95, 0.34, 0.28],
    },
    FluidSiteTemplate {
        local_a: [0.604, 0.0, 0.0],
        mass_amu: 15.999,
        sigma_a: 3.02,
        eps_ev: 0.004_222_49,
        charge_e: 0.0,
        vis_radius_a: 1.28,
        rgb: [0.95, 0.34, 0.28],
    },
];

// Linear Carbon Dioxide O=C=O (`r_CO = 1.160 Å`, TraPPE-CO2 Potoff & Siepmann 2001:
// `C: σ = 2.80 Å, ε/k_B = 27.0 K, q = +0.70 e`; `O: σ = 3.05 Å, ε/k_B = 79.0 K, q = -0.35 e`, along X).
const SITES_CO2: [FluidSiteTemplate; 3] = [
    FluidSiteTemplate {
        local_a: [0.0, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 2.80,
        eps_ev: 0.002_326_68,
        charge_e: 0.70,
        vis_radius_a: 1.35,
        rgb: [0.28, 0.32, 0.38],
    },
    FluidSiteTemplate {
        local_a: [-1.160, 0.0, 0.0],
        mass_amu: 15.999,
        sigma_a: 3.05,
        eps_ev: 0.006_807_69,
        charge_e: -0.35,
        vis_radius_a: 1.30,
        rgb: [0.92, 0.24, 0.22],
    },
    FluidSiteTemplate {
        local_a: [1.160, 0.0, 0.0],
        mass_amu: 15.999,
        sigma_a: 3.05,
        eps_ev: 0.006_807_69,
        charge_e: -0.35,
        vis_radius_a: 1.30,
        rgb: [0.92, 0.24, 0.22],
    },
];

// Tetrahedral CH4 (`r_CH = 1.09 Å`, `a = 1.09 / sqrt(3) = 0.629312 Å`).
const CH4_A: f64 = 0.629_312;
const SITES_CH4: [FluidSiteTemplate; 5] = [
    FluidSiteTemplate {
        local_a: [0.0, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 3.431,
        eps_ev: 0.004_55,
        charge_e: 0.0,
        vis_radius_a: 1.55,
        rgb: [0.30, 0.34, 0.40],
    },
    FluidSiteTemplate {
        local_a: [CH4_A, CH4_A, CH4_A],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.93, 0.98],
    },
    FluidSiteTemplate {
        local_a: [CH4_A, -CH4_A, -CH4_A],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.93, 0.98],
    },
    FluidSiteTemplate {
        local_a: [-CH4_A, CH4_A, -CH4_A],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.93, 0.98],
    },
    FluidSiteTemplate {
        local_a: [-CH4_A, -CH4_A, CH4_A],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.05,
        rgb: [0.88, 0.93, 0.98],
    },
];

// TIP3P H2O (`r_OH = 0.9572 Å`, `theta = 104.52°`, exact COM at origin along Y).
const SITES_H2O: [FluidSiteTemplate; 3] = [
    FluidSiteTemplate {
        local_a: [0.0, -0.065_56, 0.0],
        mass_amu: 15.999,
        sigma_a: 3.1506,
        eps_ev: 0.006_596,
        charge_e: -0.834,
        vis_radius_a: 1.45,
        rgb: [0.92, 0.25, 0.25],
    },
    FluidSiteTemplate {
        local_a: [0.756_95, 0.520_32, 0.0],
        mass_amu: 1.00794,
        sigma_a: 1.80,
        eps_ev: 0.000_60,
        charge_e: 0.417,
        vis_radius_a: 0.95,
        rgb: [0.90, 0.95, 1.0],
    },
    FluidSiteTemplate {
        local_a: [-0.756_95, 0.520_32, 0.0],
        mass_amu: 1.00794,
        sigma_a: 1.80,
        eps_ev: 0.000_60,
        charge_e: 0.417,
        vis_radius_a: 0.95,
        rgb: [0.90, 0.95, 1.0],
    },
];

// Linear Acetylene H–C≡C–H (`r_CC = 1.203 Å`, `r_CH = 1.060 Å`, along X).
const SITES_C2H2: [FluidSiteTemplate; 4] = [
    FluidSiteTemplate {
        local_a: [-0.6015, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 3.431,
        eps_ev: 0.004_55,
        charge_e: 0.0,
        vis_radius_a: 1.45,
        rgb: [0.98, 0.68, 0.20],
    },
    FluidSiteTemplate {
        local_a: [0.6015, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 3.431,
        eps_ev: 0.004_55,
        charge_e: 0.0,
        vis_radius_a: 1.45,
        rgb: [0.98, 0.68, 0.20],
    },
    FluidSiteTemplate {
        local_a: [-1.6615, 0.0, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.00,
        rgb: [0.92, 0.96, 1.0],
    },
    FluidSiteTemplate {
        local_a: [1.6615, 0.0, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 1.00,
        rgb: [0.92, 0.96, 1.0],
    },
];

// Planar Ethylene H2C=CH2 (`r_CC = 1.339 Å`, `r_CH = 1.087 Å`, `HCH = 117.4°`, in XY plane).
const SITES_C2H4: [FluidSiteTemplate; 6] = [
    FluidSiteTemplate {
        local_a: [-0.6695, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 3.431,
        eps_ev: 0.004_55,
        charge_e: 0.0,
        vis_radius_a: 1.45,
        rgb: [0.92, 0.52, 0.22],
    },
    FluidSiteTemplate {
        local_a: [0.6695, 0.0, 0.0],
        mass_amu: 12.011,
        sigma_a: 3.431,
        eps_ev: 0.004_55,
        charge_e: 0.0,
        vis_radius_a: 1.45,
        rgb: [0.92, 0.52, 0.22],
    },
    FluidSiteTemplate {
        local_a: [-1.235, 0.928, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 0.98,
        rgb: [0.90, 0.95, 1.0],
    },
    FluidSiteTemplate {
        local_a: [-1.235, -0.928, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 0.98,
        rgb: [0.90, 0.95, 1.0],
    },
    FluidSiteTemplate {
        local_a: [1.235, 0.928, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 0.98,
        rgb: [0.90, 0.95, 1.0],
    },
    FluidSiteTemplate {
        local_a: [1.235, -0.928, 0.0],
        mass_amu: 1.00794,
        sigma_a: 2.571,
        eps_ev: 0.001_91,
        charge_e: 0.0,
        vis_radius_a: 0.98,
        rgb: [0.90, 0.95, 1.0],
    },
];

/// Cavity volume geometry for packing explicit working-fluid molecules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum FluidVolumeSpec {
    /// Axis-aligned rectangular cavity (`Å`).
    Box {
        /// Minimum corner `[x, y, z]` (`Å`).
        min_a: [f64; 3],
        /// Maximum corner `[x, y, z]` (`Å`).
        max_a: [f64; 3],
    },
    /// Cylindrical chamber cavity (`Å`).
    Cylinder {
        /// Cylinder center `[x, y, z]` (`Å`).
        center_a: [f64; 3],
        /// Cylinder axis direction unit vector.
        axis: [f64; 3],
        /// Inner cavity radius (`Å`).
        radius_a: f64,
        /// Half-length along `axis` (`Å`).
        half_length_a: f64,
    },
}

impl FluidVolumeSpec {
    /// Geometric volume in cubic Ångströms (`Å³`).
    #[must_use]
    pub fn volume_a3(&self) -> f64 {
        match *self {
            Self::Box { min_a, max_a } => ((max_a[0] - min_a[0]).max(0.0)
                * (max_a[1] - min_a[1]).max(0.0)
                * (max_a[2] - min_a[2]).max(0.0))
            .max(1.0),
            Self::Cylinder {
                radius_a,
                half_length_a,
                ..
            } => {
                (std::f64::consts::PI * radius_a.max(0.0).powi(2) * (2.0 * half_length_a.max(0.0)))
                    .max(1.0)
            }
        }
    }

    /// Geometric volume in SI cubic meters (`m³`).
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        self.volume_a3() * 1.0e-30
    }

    /// Center of the cavity volume (`Å`).
    #[must_use]
    pub fn center_a(&self) -> DVec3 {
        match *self {
            Self::Box { min_a, max_a } => {
                0.5 * (DVec3::from_array(min_a) + DVec3::from_array(max_a))
            }
            Self::Cylinder { center_a, .. } => DVec3::from_array(center_a),
        }
    }

    /// Bounding AABB `(min_a, max_a)` (`Å`).
    #[must_use]
    pub fn aabb_a(&self) -> (DVec3, DVec3) {
        match *self {
            Self::Box { min_a, max_a } => (DVec3::from_array(min_a), DVec3::from_array(max_a)),
            Self::Cylinder {
                center_a,
                axis,
                radius_a,
                half_length_a,
            } => {
                let c = DVec3::from_array(center_a);
                let a = DVec3::from_array(axis).normalize_or(DVec3::Z);
                let r = radius_a.abs();
                let hl = half_length_a.abs();
                let ext = DVec3::new(
                    hl * a.x.abs() + r * (1.0 - a.x * a.x).max(0.0).sqrt(),
                    hl * a.y.abs() + r * (1.0 - a.y * a.y).max(0.0).sqrt(),
                    hl * a.z.abs() + r * (1.0 - a.z * a.z).max(0.0).sqrt(),
                );
                (c - ext, c + ext)
            }
        }
    }

    /// Returns `true` if point `p` (`Å`) lies inside the cavity volume with optional wall margin.
    #[must_use]
    pub fn contains_with_margin(&self, p: DVec3, margin_a: f64) -> bool {
        match *self {
            Self::Box { min_a, max_a } => {
                p.x >= min_a[0] + margin_a
                    && p.x <= max_a[0] - margin_a
                    && p.y >= min_a[1] + margin_a
                    && p.y <= max_a[1] - margin_a
                    && p.z >= min_a[2] + margin_a
                    && p.z <= max_a[2] - margin_a
            }
            Self::Cylinder {
                center_a,
                axis,
                radius_a,
                half_length_a,
            } => {
                let rel = p - DVec3::from_array(center_a);
                let a = DVec3::from_array(axis).normalize_or(DVec3::Z);
                let z = rel.dot(a);
                let r2 = (rel - a * z).length_squared();
                let r_eff = (radius_a - margin_a).max(0.0);
                let hl_eff = (half_length_a - margin_a).max(0.0);
                z.abs() <= hl_eff && r2 <= r_eff * r_eff
            }
        }
    }
}

/// Optional exhaust/sensing port plane for measuring molecular throughput (`molecules/ns`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FluidPortPlane {
    /// Point lying on the port plane (`Å`).
    pub origin_a: [f64; 3],
    /// Outward unit normal vector pointing in the positive flow direction.
    pub normal: [f64; 3],
    /// Optional transverse aperture radius (`Å`) around `origin_a` (`None` = infinite plane).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture_radius_a: Option<f64>,
}

/// Declarative specification of one working-fluid / feedstock zone inside [`crate::MachineSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluidZoneSpec {
    /// Plain-language zone label (e.g. `"Compression Chamber (Ne)"`).
    pub name: String,
    /// Molecular species (`Ne`, `Ar`, `H2`, `CH4`, `H2O`, `C2H2`, `C2H4`).
    pub species: FluidSpecies,
    /// Number of explicit molecules to pack (`0` = compute from `target_pressure_mpa` via `PV=NkT`).
    #[serde(default)]
    pub molecule_count: usize,
    /// Target initial chamber pressure (`MPa`, used when `molecule_count == 0`).
    #[serde(default)]
    pub target_pressure_mpa: Option<f64>,
    /// Packing cavity geometry (`Box` or `Cylinder`).
    pub volume: FluidVolumeSpec,
    /// Initial Maxwell–Boltzmann gas temperature (`K`, default `300.0`).
    #[serde(default = "default_fluid_temp_k")]
    pub temperature_k: f64,
    /// Optional exhaust/flow sensing port plane for `molecules/ns` throughput telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_plane: Option<FluidPortPlane>,
    /// Optional explicit containment bounding walls (for idealized cavity tests without solid atoms).
    #[serde(default)]
    pub enforce_volume_walls: bool,
    /// Deterministic packing & thermal velocity seed.
    #[serde(default = "default_fluid_seed")]
    pub seed: u64,
}

const fn default_fluid_temp_k() -> f64 {
    300.0
}

const fn default_fluid_seed() -> u64 {
    0xF101_D000_0000_0042
}

/// Lightweight GPU-renderable sphere descriptor for one live fluid interaction site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidSiteRender {
    /// Live world-space position (`Å`).
    pub pos_a: [f32; 3],
    /// Space-filling visual radius (`Å`).
    pub radius_a: f32,
    /// Linear sRGB color `[r, g, b]`.
    pub color_rgb: [f32; 3],
}

/// Live thermodynamic & flow telemetry for the explicit working fluid.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FluidTelemetry {
    /// Total explicit working-fluid molecules currently simulated.
    pub molecule_count: usize,
    /// Total interaction sites across all molecules.
    pub site_count: usize,
    /// Smoothed live chamber virial pressure (`MPa`).
    pub pressure_mpa: f64,
    /// Cumulative time-averaged internal Clausius virial pressure (`MPa`).
    pub mean_virial_pressure_mpa: f64,
    /// Cumulative time-averaged direct wall-collision virial pressure (`MPa`).
    pub mean_wall_pressure_mpa: f64,
    /// Instantaneous translational + rotational gas temperature (`K`).
    pub gas_temp_k: f64,
    /// Net molecules transported across declared exhaust port planes.
    pub net_ejected_molecules: i64,
    /// Average exhaust port throughput (`molecules / ns`).
    pub throughput_mol_per_ns: f64,
}

/// Solid wall atom cached for fast fluid–wall contact evaluation.
#[derive(Debug, Clone, Copy)]
struct WallAtom {
    part_id: usize,
    rest_pos_a: DVec3,
    world_pos_a: DVec3,
    sigma_a: f64,
    eps_ev: f64,
    charge_e: f64,
}

/// One live 6-DOF rigid fluid molecule.
#[derive(Debug, Clone)]
struct FluidMolecule {
    zone_idx: usize,
    species: FluidSpecies,
    n_sites: usize,
    /// Translational + rotational active DOFs (`3` monatomic, `5` linear, `6` nonlinear).
    dof_count: usize,
    mass_kg: f64,
    inv_mass_kg: f64,
    i_prin: DVec3,
    inv_i_prin: DVec3,
    bound_radius_a: f64,
    /// Live world COM (`m`), orientation quaternion, linear momentum (`kg·m/s`), body angular momentum (`kg·m²·rad/s`).
    x_m: DVec3,
    q_rot: DQuat,
    p_lin: DVec3,
    l_body: DVec3,
    /// Cached world site coordinates (`Å`).
    world_sites_a: [DVec3; MAX_FLUID_SITES],
    /// Accumulated conservative world force (`N`) and COM torque (`N·m`).
    f_world_n: DVec3,
    tau_world_nm: DVec3,
    /// Separate wall-only force (`N`) for exact Clausius wall-virial pressure readout.
    f_wall_n: DVec3,
    /// Previous signed distance to the zone's port plane (for crossing detection).
    prev_port_side: i8,
    /// Initial state for deterministic `reset()`.
    x_init_m: DVec3,
    q_init: DQuat,
    p_init: DVec3,
    l_init: DVec3,
}

impl FluidMolecule {
    fn new(
        zone_idx: usize,
        species: FluidSpecies,
        pos_a: DVec3,
        q_rot: DQuat,
        vel_ms: DVec3,
        omega_body: DVec3,
    ) -> Self {
        let tpl = species.site_template();
        let n_sites = tpl.len().min(MAX_FLUID_SITES);
        let mut mass_amu = 0.0_f64;
        let mut bound_r = 0.0_f64;
        for s in tpl.iter().take(n_sites) {
            mass_amu += s.mass_amu;
            bound_r = bound_r.max(DVec3::from_array(s.local_a).length());
        }
        let mass_kg = (mass_amu * AMU_TO_KG).max(1.0e-27);
        let mut i_xx = 0.0_f64;
        let mut i_yy = 0.0_f64;
        let mut i_zz = 0.0_f64;
        for s in tpl.iter().take(n_sites) {
            let m = s.mass_amu * AMU_TO_KG;
            let r = DVec3::from_array(s.local_a) * ANGSTROM_TO_M;
            i_xx += m * (r.y * r.y + r.z * r.z);
            i_yy += m * (r.x * r.x + r.z * r.z);
            i_zz += m * (r.x * r.x + r.y * r.y);
        }
        let i_prin = DVec3::new(i_xx, i_yy, i_zz);
        let inv_i_prin = DVec3::new(
            if i_xx > 1.0e-50 { 1.0 / i_xx } else { 0.0 },
            if i_yy > 1.0e-50 { 1.0 / i_yy } else { 0.0 },
            if i_zz > 1.0e-50 { 1.0 / i_zz } else { 0.0 },
        );
        let rot_dofs = usize::from(inv_i_prin.x > 0.0)
            + usize::from(inv_i_prin.y > 0.0)
            + usize::from(inv_i_prin.z > 0.0);
        let dof_count = 3 + rot_dofs;
        let x_m = pos_a * ANGSTROM_TO_M;
        let p_lin = vel_ms * mass_kg;
        let l_body = DVec3::new(
            if inv_i_prin.x > 0.0 {
                omega_body.x * i_prin.x
            } else {
                0.0
            },
            if inv_i_prin.y > 0.0 {
                omega_body.y * i_prin.y
            } else {
                0.0
            },
            if inv_i_prin.z > 0.0 {
                omega_body.z * i_prin.z
            } else {
                0.0
            },
        );
        let mut mol = Self {
            zone_idx,
            species,
            n_sites,
            dof_count,
            mass_kg,
            inv_mass_kg: 1.0 / mass_kg,
            i_prin,
            inv_i_prin,
            bound_radius_a: bound_r,
            x_m,
            q_rot: q_rot.normalize(),
            p_lin,
            l_body,
            world_sites_a: [DVec3::ZERO; MAX_FLUID_SITES],
            f_world_n: DVec3::ZERO,
            tau_world_nm: DVec3::ZERO,
            f_wall_n: DVec3::ZERO,
            prev_port_side: 0,
            x_init_m: x_m,
            q_init: q_rot.normalize(),
            p_init: p_lin,
            l_init: l_body,
        };
        mol.refresh_world_sites();
        mol
    }

    #[inline]
    fn refresh_world_sites(&mut self) {
        let com_a = self.x_m / ANGSTROM_TO_M;
        let tpl = self.species.site_template();
        if self.n_sites == 1 {
            self.world_sites_a[0] = com_a;
        } else {
            for (i, s) in tpl.iter().take(self.n_sites).enumerate() {
                self.world_sites_a[i] = com_a + self.q_rot * DVec3::from_array(s.local_a);
            }
        }
    }

    #[inline]
    fn trans_ke_j(&self) -> f64 {
        0.5 * self.p_lin.length_squared() * self.inv_mass_kg
    }

    #[inline]
    fn rot_ke_j(&self) -> f64 {
        0.5 * (self.l_body.x * self.l_body.x * self.inv_i_prin.x
            + self.l_body.y * self.l_body.y * self.inv_i_prin.y
            + self.l_body.z * self.l_body.z * self.inv_i_prin.z)
    }

    #[inline]
    fn kinetic_energy_j(&self) -> f64 {
        self.trans_ke_j() + self.rot_ke_j()
    }

    #[inline]
    fn dlm_rot_step(&mut self, axis: usize, dt: f64) {
        let (inv_i, l_comp, axis_vec) = match axis {
            0 => (self.inv_i_prin.x, self.l_body.x, DVec3::X),
            1 => (self.inv_i_prin.y, self.l_body.y, DVec3::Y),
            _ => (self.inv_i_prin.z, self.l_body.z, DVec3::Z),
        };
        if inv_i == 0.0 || l_comp == 0.0 {
            return;
        }
        let angle = (l_comp * inv_i) * dt;
        let dq = DQuat::from_axis_angle(axis_vec, angle);
        self.q_rot = (self.q_rot * dq).normalize();
        let (sa, ca) = angle.sin_cos();
        match axis {
            0 => {
                let ly = ca * self.l_body.y + sa * self.l_body.z;
                let lz = -sa * self.l_body.y + ca * self.l_body.z;
                self.l_body.y = ly;
                self.l_body.z = lz;
            }
            1 => {
                let lx = ca * self.l_body.x - sa * self.l_body.z;
                let lz = sa * self.l_body.x + ca * self.l_body.z;
                self.l_body.x = lx;
                self.l_body.z = lz;
            }
            _ => {
                let lx = ca * self.l_body.x + sa * self.l_body.y;
                let ly = -sa * self.l_body.x + ca * self.l_body.y;
                self.l_body.x = lx;
                self.l_body.y = ly;
            }
        }
    }

    #[inline]
    fn drift_a(&mut self, dt: f64) {
        self.x_m += dt * (self.p_lin * self.inv_mass_kg);
        if self.dof_count > 3 {
            let half = 0.5 * dt;
            self.dlm_rot_step(0, half);
            self.dlm_rot_step(1, half);
            self.dlm_rot_step(2, dt);
            self.dlm_rot_step(1, half);
            self.dlm_rot_step(0, half);
        }
    }

    #[inline]
    fn kick_b(&mut self, half_dt: f64) {
        self.p_lin += half_dt * self.f_world_n;
        if self.dof_count > 3 {
            let tau_b = self.q_rot.conjugate() * self.tau_world_nm;
            self.l_body.x += if self.inv_i_prin.x > 0.0 {
                half_dt * tau_b.x
            } else {
                0.0
            };
            self.l_body.y += if self.inv_i_prin.y > 0.0 {
                half_dt * tau_b.y
            } else {
                0.0
            };
            self.l_body.z += if self.inv_i_prin.z > 0.0 {
                half_dt * tau_b.z
            } else {
                0.0
            };
        }
    }

    fn reset(&mut self) {
        self.x_m = self.x_init_m;
        self.q_rot = self.q_init;
        self.p_lin = self.p_init;
        self.l_body = self.l_init;
        self.f_world_n = DVec3::ZERO;
        self.tau_world_nm = DVec3::ZERO;
        self.f_wall_n = DVec3::ZERO;
        self.refresh_world_sites();
    }
}

/// Compact open-addressed spatial hash for fast static/dynamic wall-atom lookups (`O(1)` query).
#[derive(Debug, Clone)]
struct WallCellGrid {
    inv_cell: f64,
    bucket_mask: usize,
    heads: Vec<u32>,
    next: Vec<u32>,
    cell_keys: Vec<[i32; 3]>,
}

impl WallCellGrid {
    fn new(cell_size: f64, capacity: usize) -> Self {
        let cap = capacity.max(64);
        let buckets = (cap * 2).next_power_of_two().max(256);
        Self {
            inv_cell: 1.0 / cell_size.max(1.0),
            bucket_mask: buckets - 1,
            heads: vec![u32::MAX; buckets],
            next: Vec::with_capacity(cap),
            cell_keys: Vec::with_capacity(cap),
        }
    }

    fn clear_and_build(&mut self, atoms: &[WallAtom]) {
        let cap = atoms.len().max(64);
        let needed_buckets = (cap * 2).next_power_of_two().max(256);
        if self.heads.len() < needed_buckets {
            self.heads.resize(needed_buckets, u32::MAX);
            self.bucket_mask = needed_buckets - 1;
        } else {
            self.heads.fill(u32::MAX);
        }
        self.next.clear();
        self.cell_keys.clear();
        for (idx, a) in atoms.iter().enumerate() {
            let key = self.cell_coord(a.world_pos_a);
            let bucket = self.hash_cell(key);
            let prev = self.heads[bucket];
            if let Ok(u) = u32::try_from(idx) {
                self.heads[bucket] = u;
            }
            self.next.push(prev);
            self.cell_keys.push(key);
        }
    }

    #[inline]
    fn cell_coord(&self, p: DVec3) -> [i32; 3] {
        [
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        ]
    }

    #[inline]
    fn hash_cell(&self, c: [i32; 3]) -> usize {
        let h = (c[0].wrapping_mul(73_856_093)
            ^ c[1].wrapping_mul(19_349_663)
            ^ c[2].wrapping_mul(83_492_791)) as usize;
        h & self.bucket_mask
    }

    #[inline]
    fn for_each_neighbor(&self, p: DVec3, mut f: impl FnMut(usize)) {
        let [cx, cy, cz] = self.cell_coord(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [cx + dx, cy + dy, cz + dz];
                    let mut cur = self.heads[self.hash_cell(key)];
                    while cur != u32::MAX {
                        let idx = cur as usize;
                        if self.cell_keys[idx] == key {
                            f(idx);
                        }
                        cur = self.next[idx];
                    }
                }
            }
        }
    }
}

/// Lightweight deterministic SplitMix64 + Box-Muller PRNG for reproducible gas packing & BAOAB.
#[derive(Debug, Clone)]
struct FluidRng {
    state: u64,
    spare: Option<f64>,
}

impl FluidRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform().max(1.0e-15);
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = std::f64::consts::TAU * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

/// Stateful explicit 6-DOF working-fluid simulator coupled bidirectionally to solid machine parts.
#[derive(Debug, Clone)]
pub struct FluidEngine {
    zones: Vec<FluidZoneSpec>,
    molecules: Vec<FluidMolecule>,
    static_walls: Vec<WallAtom>,
    static_grid: WallCellGrid,
    movable_walls: Vec<WallAtom>,
    movable_grid: WallCellGrid,
    part_wrenches: Vec<PartWrench>,
    potential_j: f64,
    mol_mol_virial_j: f64,
    wall_virial_j: f64,
    total_volume_m3: f64,
    smoothed_pressure_mpa: f64,
    cum_virial_pressure_mpa_sum: f64,
    cum_wall_pressure_mpa_sum: f64,
    pressure_samples: u64,
    net_ejected_molecules: i64,
    elapsed_s: f64,
    rng: FluidRng,
}

impl FluidEngine {
    /// Constructs an empty (zero-overhead) fluid engine when a machine has no `fluid_zones`.
    #[must_use]
    pub fn empty(num_parts: usize) -> Self {
        Self {
            zones: Vec::new(),
            molecules: Vec::new(),
            static_walls: Vec::new(),
            static_grid: WallCellGrid::new(FLUID_CUTOFF_A, 64),
            movable_walls: Vec::new(),
            movable_grid: WallCellGrid::new(FLUID_CUTOFF_A, 64),
            part_wrenches: vec![PartWrench::default(); num_parts],
            potential_j: 0.0,
            mol_mol_virial_j: 0.0,
            wall_virial_j: 0.0,
            total_volume_m3: 1.0e-27,
            smoothed_pressure_mpa: 0.0,
            cum_virial_pressure_mpa_sum: 0.0,
            cum_wall_pressure_mpa_sum: 0.0,
            pressure_samples: 0,
            net_ejected_molecules: 0,
            elapsed_s: 0.0,
            rng: FluidRng::new(default_fluid_seed()),
        }
    }

    /// Packs explicit 6-DOF working-fluid molecules inside `zones`, avoiding overlap with every
    /// solid atom in `assembly`, and builds static/dynamic surface wall grids for exact 2-way contact.
    /// Builds a working-fluid engine from `assembly` and `zones` using the default
    /// [`crate::PartialChargeMode`] for polar wall-fluid Wolf/DSF electrostatics.
    #[must_use]
    pub fn from_assembly(
        assembly: &Assembly,
        num_parts: usize,
        movable_parts: &[bool],
        zones: &[FluidZoneSpec],
    ) -> Self {
        Self::from_assembly_with_charges(
            assembly,
            num_parts,
            movable_parts,
            zones,
            crate::PartialChargeMode::default(),
            None,
        )
    }

    /// Builds a working-fluid engine with an explicit [`crate::PartialChargeMode`] (`Neural`,
    /// `Gasteiger`, or `Off`) and optional custom [`crate::PolarChargeModel`] for polar wall
    /// interactions (e.g. `CO₂` quadrupoles & `H₂O` dipoles inside fluorinated/hydroxylated pores).
    #[must_use]
    pub fn from_assembly_with_charges(
        assembly: &Assembly,
        num_parts: usize,
        movable_parts: &[bool],
        zones: &[FluidZoneSpec],
        charge_mode: crate::PartialChargeMode,
        custom_polar_model: Option<&crate::PolarChargeModel>,
    ) -> Self {
        if zones.is_empty() {
            return Self::empty(num_parts);
        }

        // Partition solid surface atoms into static (frozen) vs movable wall clouds.
        let n_atoms = assembly.atoms.len();
        let mut kept = vec![false; n_atoms];
        for (i, atom) in assembly.atoms.iter().enumerate() {
            if atom.bonds.len() < 4 {
                kept[i] = true;
                for b in &atom.bonds {
                    let j = b.target();
                    if j < n_atoms {
                        kept[j] = true;
                    }
                }
            }
        }
        let charges = crate::compute_partial_charges(assembly, charge_mode, custom_polar_model);
        // Mark truly polar surface dipoles (`|q| >= 0.12 e`) together with their 1-hop covalent
        // partners so every polar bond dipole (C–F, C–O, C–N, Si–O, B–N, ...) keeps BOTH poles
        // intact while nonpolar C–H barrel walls skip unnecessary Wolf `erfc` calls.
        let mut polar_dipole = vec![false; n_atoms];
        if charge_mode != crate::PartialChargeMode::Off {
            for (i, atom) in assembly.atoms.iter().enumerate() {
                if charges[i].abs() >= 0.12 {
                    polar_dipole[i] = true;
                    for b in &atom.bonds {
                        let j = b.target();
                        if j < n_atoms {
                            polar_dipole[j] = true;
                        }
                    }
                }
            }
        }
        let mut static_walls = Vec::new();
        let mut movable_walls = Vec::new();
        for (i, atom) in assembly.atoms.iter().enumerate() {
            if !kept[i] {
                continue;
            }
            let pid = usize::from(atom.part_id);
            if pid >= num_parts {
                continue;
            }
            let (sigma_a, eps_ev) = lj_params_for_element(atom.element);
            let p = DVec3::from_array(atom.pos);
            let q_i = if polar_dipole[i] { charges[i] } else { 0.0 };
            let wa = WallAtom {
                part_id: pid,
                rest_pos_a: p,
                world_pos_a: p,
                sigma_a,
                eps_ev,
                charge_e: q_i,
            };
            if movable_parts.get(pid).copied().unwrap_or(false) {
                movable_walls.push(wa);
            } else {
                static_walls.push(wa);
            }
        }
        // Enforce exact per-part surface charge neutrality across all charged wall atoms so
        // dipole-carrying surfaces never accumulate a spurious net monopole charge.
        let mut sum_q = vec![0.0_f64; num_parts];
        let mut count_q = vec![0usize; num_parts];
        for wa in static_walls.iter().chain(movable_walls.iter()) {
            if wa.charge_e != 0.0 {
                sum_q[wa.part_id] += wa.charge_e;
                count_q[wa.part_id] += 1;
            }
        }
        for wa in static_walls.iter_mut().chain(movable_walls.iter_mut()) {
            if wa.charge_e != 0.0 && count_q[wa.part_id] > 0 && sum_q[wa.part_id].abs() > 1.0e-12 {
                wa.charge_e -= sum_q[wa.part_id] / (count_q[wa.part_id] as f64);
            }
        }

        let mut static_grid = WallCellGrid::new(FLUID_CUTOFF_A, static_walls.len());
        static_grid.clear_and_build(&static_walls);
        let mut movable_grid = WallCellGrid::new(FLUID_CUTOFF_A, movable_walls.len());
        movable_grid.clear_and_build(&movable_walls);

        let all_solid_pos: Vec<DVec3> = assembly
            .atoms
            .iter()
            .map(|a| DVec3::from_array(a.pos))
            .collect();

        let mut molecules = Vec::new();
        let mut all_placed: Vec<(DVec3, f64)> = Vec::new();
        let mut total_vol_m3 = 0.0_f64;

        for (z_idx, zone) in zones.iter().enumerate() {
            // Avoid double-counting chamber volume when multiple species share one volume (gas mixture).
            let duplicate_volume = zones[..z_idx].iter().any(|prev| prev.volume == zone.volume);
            if !duplicate_volume {
                total_vol_m3 += zone.volume.volume_m3();
            }
            let mut rng = FluidRng::new(zone.seed.wrapping_add(z_idx as u64 * 0x9E37_79B9));
            let target_n = if zone.molecule_count > 0 {
                zone.molecule_count.min(512)
            } else if let Some(p_mpa) = zone.target_pressure_mpa {
                let p_pa = p_mpa.max(0.0) * 1.0e6;
                let kbt = BOLTZMANN_J_PER_K * zone.temperature_k.max(1.0);
                ((p_pa * zone.volume.volume_m3()) / kbt)
                    .round()
                    .clamp(1.0, 512.0) as usize
            } else {
                32
            };

            let r_pack = zone.species.packing_radius_a();
            let wall_clear = (r_pack + 1.45).max(2.65);
            let wall_clear2 = wall_clear * wall_clear;
            let (bmin, bmax) = zone.volume.aabb_a();
            let span = (bmax - bmin).max(DVec3::splat(0.5));
            let wall_margin = if zone.enforce_volume_walls { 1.4 } else { 0.4 };

            // Deterministic jittered 3D grid packing with random fallback.
            let mut placed: Vec<DVec3> = Vec::with_capacity(target_n);
            let n_side = ((target_n as f64).cbrt().ceil() as usize).max(2);
            let mut candidates: Vec<DVec3> = Vec::new();
            let step_grid = n_side + 2;
            for ix in 0..step_grid {
                for iy in 0..step_grid {
                    for iz in 0..step_grid {
                        let fx = (ix as f64 + 0.5 + 0.25 * (rng.next_uniform() - 0.5))
                            / (step_grid as f64);
                        let fy = (iy as f64 + 0.5 + 0.25 * (rng.next_uniform() - 0.5))
                            / (step_grid as f64);
                        let fz = (iz as f64 + 0.5 + 0.25 * (rng.next_uniform() - 0.5))
                            / (step_grid as f64);
                        let p = bmin + DVec3::new(fx * span.x, fy * span.y, fz * span.z);
                        if zone.volume.contains_with_margin(p, wall_margin) {
                            candidates.push(p);
                        }
                    }
                }
            }
            // Shuffle candidates deterministically so packing fills cavity uniformly.
            for k in (1..candidates.len()).rev() {
                let j = (rng.next_u64() as usize) % (k + 1);
                candidates.swap(k, j);
            }

            let is_clear = |p: DVec3, placed_all: &[(DVec3, f64)]| -> bool {
                for &(q, rq) in placed_all {
                    let min_d = ((r_pack + rq) * 0.92).max(2.60);
                    if p.distance_squared(q) < min_d * min_d {
                        return false;
                    }
                }
                for &s in &all_solid_pos {
                    if p.distance_squared(s) < wall_clear2 {
                        return false;
                    }
                }
                true
            };

            for p in candidates {
                if placed.len() >= target_n {
                    break;
                }
                if is_clear(p, &all_placed) {
                    placed.push(p);
                    all_placed.push((p, r_pack));
                }
            }
            // Extra random rejection attempts if lattice packing left remaining capacity.
            for _ in 0..(target_n * 30).min(4000) {
                if placed.len() >= target_n {
                    break;
                }
                let p = bmin
                    + DVec3::new(
                        rng.next_uniform() * span.x,
                        rng.next_uniform() * span.y,
                        rng.next_uniform() * span.z,
                    );
                if zone.volume.contains_with_margin(p, wall_margin) && is_clear(p, &all_placed) {
                    placed.push(p);
                    all_placed.push((p, r_pack));
                }
            }

            // Assign exact Maxwell-Boltzmann translational & rotational velocities at `zone.temperature_k`.
            let kbt = BOLTZMANN_J_PER_K * zone.temperature_k.max(0.0);
            let start_idx = molecules.len();
            for p in placed {
                // Random uniform unit quaternion via Shoemake / Gaussian normalization.
                let q = DQuat::from_xyzw(
                    rng.next_normal(),
                    rng.next_normal(),
                    rng.next_normal(),
                    rng.next_normal(),
                )
                .normalize();
                let mut mol =
                    FluidMolecule::new(z_idx, zone.species, p, q, DVec3::ZERO, DVec3::ZERO);
                if kbt > 0.0 {
                    let sig_v = (kbt * mol.inv_mass_kg).sqrt();
                    let vel = DVec3::new(
                        sig_v * rng.next_normal(),
                        sig_v * rng.next_normal(),
                        sig_v * rng.next_normal(),
                    );
                    mol.p_lin = vel * mol.mass_kg;
                    mol.l_body = DVec3::new(
                        if mol.inv_i_prin.x > 0.0 {
                            (kbt * mol.i_prin.x).sqrt() * rng.next_normal()
                        } else {
                            0.0
                        },
                        if mol.inv_i_prin.y > 0.0 {
                            (kbt * mol.i_prin.y).sqrt() * rng.next_normal()
                        } else {
                            0.0
                        },
                        if mol.inv_i_prin.z > 0.0 {
                            (kbt * mol.i_prin.z).sqrt() * rng.next_normal()
                        } else {
                            0.0
                        },
                    );
                }
                if let Some(port) = zone.port_plane {
                    let n = DVec3::from_array(port.normal).normalize_or(DVec3::Z);
                    let d = (p - DVec3::from_array(port.origin_a)).dot(n);
                    mol.prev_port_side = if d >= 0.0 { 1 } else { -1 };
                }
                molecules.push(mol);
            }

            // Zero bulk center-of-mass drift velocity and rescale kinetic energy to exact `zone.temperature_k`.
            let zone_mols = &mut molecules[start_idx..];
            if zone_mols.len() >= 2 && kbt > 0.0 {
                let mut p_sum = DVec3::ZERO;
                let mut m_sum = 0.0_f64;
                for m in zone_mols.iter() {
                    p_sum += m.p_lin;
                    m_sum += m.mass_kg;
                }
                let v_drift = p_sum / m_sum.max(1.0e-30);
                for m in zone_mols.iter_mut() {
                    m.p_lin -= v_drift * m.mass_kg;
                }
                let total_dofs: usize = zone_mols.iter().map(|m| m.dof_count).sum();
                let ke_now: f64 = zone_mols.iter().map(FluidMolecule::kinetic_energy_j).sum();
                let ke_target = 0.5 * (total_dofs as f64) * kbt;
                if ke_now > 1.0e-30 {
                    let scale = (ke_target / ke_now).sqrt();
                    for m in zone_mols.iter_mut() {
                        m.p_lin *= scale;
                        m.l_body *= scale;
                    }
                }
            }
            for m in zone_mols.iter_mut() {
                m.p_init = m.p_lin;
                m.l_init = m.l_body;
            }
        }

        let mut eng = Self {
            zones: zones.to_vec(),
            molecules,
            static_walls,
            static_grid,
            movable_walls,
            movable_grid,
            part_wrenches: vec![PartWrench::default(); num_parts],
            potential_j: 0.0,
            mol_mol_virial_j: 0.0,
            wall_virial_j: 0.0,
            total_volume_m3: total_vol_m3.max(1.0e-27),
            smoothed_pressure_mpa: 0.0,
            cum_virial_pressure_mpa_sum: 0.0,
            cum_wall_pressure_mpa_sum: 0.0,
            pressure_samples: 0,
            net_ejected_molecules: 0,
            elapsed_s: 0.0,
            rng: FluidRng::new(
                zones
                    .first()
                    .map_or(default_fluid_seed(), |z| z.seed ^ 0x55AA),
            ),
        };
        let rest_states: Vec<PartSpatialState> = (0..num_parts)
            .map(|_| PartSpatialState {
                transform: RigidTransform::IDENTITY,
                world_com_a: DVec3::ZERO,
                linear_vel_ms: DVec3::ZERO,
                angular_vel_rad_s: DVec3::ZERO,
            })
            .collect();
        let _ = eng.evaluate_forces(&rest_states);
        eng
    }

    /// Returns `true` when at least one explicit fluid molecule is active.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.molecules.is_empty()
    }

    /// Number of active explicit working-fluid molecules.
    #[inline]
    #[must_use]
    pub fn molecule_count(&self) -> usize {
        self.molecules.len()
    }

    /// Total translational + rotational kinetic energy of all fluid molecules (`J`).
    #[must_use]
    pub fn kinetic_energy_j(&self) -> f64 {
        self.molecules
            .iter()
            .map(FluidMolecule::kinetic_energy_j)
            .sum()
    }

    /// Total active fluid DOFs (3 per monatomic, 5 per linear, 6 per nonlinear molecule).
    #[must_use]
    pub fn total_dofs(&self) -> usize {
        self.molecules.iter().map(|m| m.dof_count).sum()
    }

    /// Current conservative fluid–fluid + fluid–wall potential energy (`J`).
    #[inline]
    #[must_use]
    pub const fn potential_energy_j(&self) -> f64 {
        self.potential_j
    }

    /// Resets all fluid molecules back to their deterministic packed `t = 0` initial state.
    pub fn reset(&mut self) {
        self.rng = FluidRng::new(
            self.zones
                .first()
                .map_or(default_fluid_seed(), |z| z.seed ^ 0x55AA),
        );
        for m in &mut self.molecules {
            m.reset();
            if let Some(port) = self.zones[m.zone_idx].port_plane {
                let n = DVec3::from_array(port.normal).normalize_or(DVec3::Z);
                let p = m.x_m / ANGSTROM_TO_M;
                let d = (p - DVec3::from_array(port.origin_a)).dot(n);
                m.prev_port_side = if d >= 0.0 { 1 } else { -1 };
            }
        }
        self.smoothed_pressure_mpa = 0.0;
        self.cum_virial_pressure_mpa_sum = 0.0;
        self.cum_wall_pressure_mpa_sum = 0.0;
        self.pressure_samples = 0;
        self.net_ejected_molecules = 0;
        self.elapsed_s = 0.0;
    }

    /// Symplectic momentum half-kick `B(dt / 2)` for all fluid molecules.
    pub fn kick_b(&mut self, half_dt_s: f64) {
        for m in &mut self.molecules {
            m.kick_b(half_dt_s);
        }
    }

    /// Symplectic coordinate half-drift `A(dt / 2)` for all fluid molecules (5-step DLM rotation).
    pub fn drift_a(&mut self, half_dt_s: f64) {
        for m in &mut self.molecules {
            m.drift_a(half_dt_s);
        }
    }

    /// Exact Ornstein–Uhlenbeck Langevin thermostat `O(dt)` on all fluid translational & rotational
    /// momenta (`tau_fluid = 2.0 ps` gentle thermalization), returning exact bath heat `ΔQ_bath (J)`.
    /// Skipped identically (`0.0 J`) in strict NVE (`temp_k == 0.0`).
    pub fn thermostat_o(&mut self, dt_s: f64, temp_k: f64) -> f64 {
        if self.molecules.is_empty() || temp_k <= 0.0 {
            return 0.0;
        }
        let kbt = BOLTZMANN_J_PER_K * temp_k;
        let inv_tau = 1.0 / 2.0e-12; // 2 ps gentle bath coupling preserves acoustic pressure waves
        let c1 = (-inv_tau * dt_s).exp();
        let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
        let mut dq_bath = 0.0_f64;

        for m in &mut self.molecules {
            let ke0 = m.kinetic_energy_j();
            let sig_p = c2 * (m.mass_kg * kbt).sqrt();
            m.p_lin = c1 * m.p_lin
                + DVec3::new(
                    sig_p * self.rng.next_normal(),
                    sig_p * self.rng.next_normal(),
                    sig_p * self.rng.next_normal(),
                );
            if m.dof_count > 3 {
                if m.inv_i_prin.x > 0.0 {
                    m.l_body.x =
                        c1 * m.l_body.x + c2 * (m.i_prin.x * kbt).sqrt() * self.rng.next_normal();
                }
                if m.inv_i_prin.y > 0.0 {
                    m.l_body.y =
                        c1 * m.l_body.y + c2 * (m.i_prin.y * kbt).sqrt() * self.rng.next_normal();
                }
                if m.inv_i_prin.z > 0.0 {
                    m.l_body.z =
                        c1 * m.l_body.z + c2 * (m.i_prin.z * kbt).sqrt() * self.rng.next_normal();
                }
            }
            dq_bath += ke0 - m.kinetic_energy_j();
        }
        dq_bath
    }

    /// Evaluates exact `C¹`-smooth fluid–fluid and fluid–wall forces, accumulating exact Newton's
    /// 3rd Law reaction wrenches on every solid part (`&[PartWrench]`) and returning fluid potential (`J`).
    pub fn evaluate_forces(&mut self, part_states: &[PartSpatialState]) -> (f64, &[PartWrench]) {
        for w in &mut self.part_wrenches {
            *w = PartWrench::default();
        }
        if self.molecules.is_empty() {
            self.potential_j = 0.0;
            return (0.0, &self.part_wrenches);
        }

        // 1. Refresh world site positions for all molecules & movable solid walls.
        for m in &mut self.molecules {
            m.refresh_world_sites();
            m.f_world_n = DVec3::ZERO;
            m.tau_world_nm = DVec3::ZERO;
            m.f_wall_n = DVec3::ZERO;
        }
        if !self.movable_walls.is_empty() {
            for wa in &mut self.movable_walls {
                if let Some(st) = part_states.get(wa.part_id) {
                    wa.world_pos_a = st.transform.transform_point(wa.rest_pos_a);
                }
            }
            self.movable_grid.clear_and_build(&self.movable_walls);
        }

        let r_cut = FLUID_CUTOFF_A;
        let r_cut2 = r_cut * r_cut;
        let torque_scale = EV_PER_A_TO_N * ANGSTROM_TO_M;
        let mut total_u_ev = 0.0_f64;
        let mut mol_mol_virial_ev = 0.0_f64;

        // 2. Molecule–molecule pairwise interactions (O(N^2) with bounding-sphere cull: < 8 µs for N <= 128).
        let n_mol = self.molecules.len();
        for a in 0..n_mol {
            let com_a = self.molecules[a].x_m / ANGSTROM_TO_M;
            let br_a = self.molecules[a].bound_radius_a;
            let tpl_a = self.molecules[a].species.site_template();
            let na = self.molecules[a].n_sites;
            let sites_a = self.molecules[a].world_sites_a;

            let mut fa_ev = DVec3::ZERO;
            let mut taua_ev = DVec3::ZERO;

            for mol_b in self.molecules.iter_mut().skip(a + 1) {
                let com_b = mol_b.x_m / ANGSTROM_TO_M;
                let reach = br_a + mol_b.bound_radius_a + r_cut;
                if com_a.distance_squared(com_b) >= reach * reach {
                    continue;
                }
                let tpl_b = mol_b.species.site_template();
                let nb = mol_b.n_sites;
                let sites_b = mol_b.world_sites_a;

                let mut fab_ev = DVec3::ZERO;
                let mut taub_ev = DVec3::ZERO;
                for i in 0..na {
                    let pi = sites_a[i];
                    let sa = tpl_a[i];
                    for j in 0..nb {
                        let pj = sites_b[j];
                        let diff = pi - pj;
                        let r2 = diff.length_squared();
                        if r2 >= r_cut2 || r2 < 1.0e-12 {
                            continue;
                        }
                        let sb = tpl_b[j];
                        let sigma = 0.5 * (sa.sigma_a + sb.sigma_a);
                        let eps = (sa.eps_ev * sb.eps_ev).sqrt();
                        let (mut u_ev, mut f_over_r) =
                            shifted_force_lj_soft_r2(r2, sigma, eps, r_cut);
                        let qp = sa.charge_e * sb.charge_e;
                        if qp.abs() > 1.0e-4 {
                            let (ug, fg_r) = wolf_dsf_r2(r2, r_cut);
                            u_ev += qp * ug;
                            f_over_r += qp * fg_r;
                        }
                        total_u_ev += u_ev;
                        let f_vec = diff * f_over_r;
                        fab_ev += f_vec;
                        taua_ev += (pi - com_a).cross(f_vec);
                        taub_ev -= (pj - com_b).cross(f_vec);
                    }
                }
                // Molecular COM virial `r_ab · F_ab` (exact rigid-body Clausius pressure).
                mol_mol_virial_ev += (com_a - com_b).dot(fab_ev);
                fa_ev += fab_ev;
                mol_b.f_world_n -= fab_ev * EV_PER_A_TO_N;
                mol_b.tau_world_nm += taub_ev * torque_scale;
            }
            self.molecules[a].f_world_n += fa_ev * EV_PER_A_TO_N;
            self.molecules[a].tau_world_nm += taua_ev * torque_scale;
        }

        // 3. Molecule–solid-wall interactions (static housing grid + dynamic piston/valve grid)
        //    with exact Newton's 3rd Law reaction wrenches onto solid machine parts!
        let static_walls = &self.static_walls;
        let static_grid = &self.static_grid;
        let movable_walls = &self.movable_walls;
        let movable_grid = &self.movable_grid;
        let part_wrenches = &mut self.part_wrenches;

        for m in &mut self.molecules {
            let com_a = m.x_m / ANGSTROM_TO_M;
            let tpl = m.species.site_template();
            let mut f_w_ev = DVec3::ZERO;
            let mut tau_w_ev = DVec3::ZERO;

            for (i, &si) in tpl.iter().enumerate().take(m.n_sites) {
                let pi = m.world_sites_a[i];

                // Static frozen chamber walls
                if !static_walls.is_empty() {
                    static_grid.for_each_neighbor(pi, |w_idx| {
                        let wa = static_walls[w_idx];
                        let diff = pi - wa.world_pos_a;
                        let r2 = diff.length_squared();
                        if r2 >= r_cut2 || r2 < 1.0e-12 {
                            return;
                        }
                        let sigma = 0.5 * (si.sigma_a + wa.sigma_a);
                        let eps = (si.eps_ev * wa.eps_ev).sqrt();
                        let (mut u_ev, mut f_over_r) =
                            shifted_force_lj_soft_r2(r2, sigma, eps, r_cut);
                        let qp = si.charge_e * wa.charge_e;
                        if qp.abs() > 1.0e-4 {
                            let (ug, fg_r) = wolf_dsf_r2(r2, r_cut);
                            u_ev += qp * ug;
                            f_over_r += qp * fg_r;
                        }
                        total_u_ev += u_ev;
                        let f_vec = diff * f_over_r;
                        f_w_ev += f_vec;
                        tau_w_ev += (pi - com_a).cross(f_vec);
                    });
                }

                // Movable solid parts (pistons, rotors, passive check-valves): exact 2-way wrench!
                if !movable_walls.is_empty() {
                    movable_grid.for_each_neighbor(pi, |w_idx| {
                        let wa = movable_walls[w_idx];
                        let diff = pi - wa.world_pos_a;
                        let r2 = diff.length_squared();
                        if r2 >= r_cut2 || r2 < 1.0e-12 {
                            return;
                        }
                        let sigma = 0.5 * (si.sigma_a + wa.sigma_a);
                        let eps = (si.eps_ev * wa.eps_ev).sqrt();
                        let (mut u_ev, mut f_over_r) =
                            shifted_force_lj_soft_r2(r2, sigma, eps, r_cut);
                        let qp = si.charge_e * wa.charge_e;
                        if qp.abs() > 1.0e-4 {
                            let (ug, fg_r) = wolf_dsf_r2(r2, r_cut);
                            u_ev += qp * ug;
                            f_over_r += qp * fg_r;
                        }
                        total_u_ev += u_ev;
                        let f_vec = diff * f_over_r;
                        f_w_ev += f_vec;
                        tau_w_ev += (pi - com_a).cross(f_vec);

                        // Exact Newton's 3rd Law reaction wrench `-f_vec` on solid part `wa.part_id`!
                        if let Some(pw) = part_wrenches.get_mut(wa.part_id) {
                            let part_com = part_states
                                .get(wa.part_id)
                                .map_or(DVec3::ZERO, |st| st.world_com_a);
                            pw.force_cons_n -= f_vec * EV_PER_A_TO_N;
                            pw.torque_cons_nm -=
                                (wa.world_pos_a - part_com).cross(f_vec) * torque_scale;
                        }
                    });
                }
            }

            // Optional smooth soft-wall cavity containment (for standalone chamber benchmarks).
            let zone = &self.zones[m.zone_idx];
            if zone.enforce_volume_walls {
                let (u_c, f_c) = eval_volume_containment_ev(com_a, &zone.volume);
                total_u_ev += u_c;
                f_w_ev += f_c;
            }

            let f_w_n = f_w_ev * EV_PER_A_TO_N;
            m.f_wall_n = f_w_n;
            m.f_world_n += f_w_n;
            m.tau_world_nm += tau_w_ev * torque_scale;
        }

        // Exact Clausius wall-virial `-Σ (r_m - c_zone) · F_wall_m` (J).
        let mut wall_virial_j = 0.0_f64;
        for m in &self.molecules {
            let c_zone_m = self.zones[m.zone_idx].volume.center_a() * ANGSTROM_TO_M;
            wall_virial_j -= (m.x_m - c_zone_m).dot(m.f_wall_n);
        }

        self.potential_j = total_u_ev * EV_TO_J;
        self.mol_mol_virial_j = mol_mol_virial_ev * EV_TO_J;
        self.wall_virial_j = wall_virial_j;
        (self.potential_j, &self.part_wrenches)
    }

    /// Updates port-plane throughput counters and rolling Clausius virial pressure (`MPa`) after one step.
    pub fn record_step_telemetry(&mut self, dt_s: f64) {
        if self.molecules.is_empty() {
            return;
        }
        self.elapsed_s += dt_s;

        // Detect signed exhaust-port plane crossings.
        for m in &mut self.molecules {
            let Some(port) = self.zones[m.zone_idx].port_plane else {
                continue;
            };
            let n = DVec3::from_array(port.normal).normalize_or(DVec3::Z);
            let p = m.x_m / ANGSTROM_TO_M;
            let rel = p - DVec3::from_array(port.origin_a);
            let d = rel.dot(n);
            let side = if d >= 0.0 { 1 } else { -1 };
            if side != m.prev_port_side && m.prev_port_side != 0 {
                let in_aperture = match port.aperture_radius_a {
                    Some(r_ap) => (rel - n * d).length_squared() <= r_ap * r_ap,
                    None => true,
                };
                if in_aperture {
                    if side > m.prev_port_side {
                        self.net_ejected_molecules += 1;
                    } else {
                        self.net_ejected_molecules -= 1;
                    }
                }
            }
            m.prev_port_side = side;
        }

        // Exact instantaneous Clausius virial pressure (`Pa -> MPa`) inside the chamber volume.
        let two_ke_trans: f64 = self.molecules.iter().map(|m| 2.0 * m.trans_ke_j()).sum();
        let inv_3v = 1.0 / (3.0 * self.total_volume_m3);
        let p_virial_mpa = ((two_ke_trans + self.mol_mol_virial_j) * inv_3v) * 1.0e-6;
        let p_wall_mpa = (self.wall_virial_j * inv_3v) * 1.0e-6;

        let alpha = (dt_s / 1.0e-12).clamp(0.002, 0.25); // 1 ps smooth display window
        if self.pressure_samples == 0 {
            self.smoothed_pressure_mpa = p_virial_mpa.max(0.0);
        } else {
            self.smoothed_pressure_mpa +=
                alpha * (p_virial_mpa.max(0.0) - self.smoothed_pressure_mpa);
        }
        self.cum_virial_pressure_mpa_sum += p_virial_mpa;
        self.cum_wall_pressure_mpa_sum += p_wall_mpa;
        self.pressure_samples += 1;
    }

    /// Returns live fluid pressure, gas temperature, and exhaust port throughput telemetry.
    #[must_use]
    pub fn telemetry(&self) -> FluidTelemetry {
        let n_mol = self.molecules.len();
        let site_count: usize = self.molecules.iter().map(|m| m.n_sites).sum();
        let dofs = self.total_dofs();
        let gas_temp_k = if dofs > 0 {
            (2.0 * self.kinetic_energy_j()) / ((dofs as f64) * BOLTZMANN_J_PER_K)
        } else {
            0.0
        };
        let samples = self.pressure_samples.max(1) as f64;
        let throughput_mol_per_ns = if self.elapsed_s > 1.0e-15 {
            (self.net_ejected_molecules as f64) / (self.elapsed_s * 1.0e9)
        } else {
            0.0
        };
        FluidTelemetry {
            molecule_count: n_mol,
            site_count,
            pressure_mpa: self.smoothed_pressure_mpa,
            mean_virial_pressure_mpa: self.cum_virial_pressure_mpa_sum / samples,
            mean_wall_pressure_mpa: self.cum_wall_pressure_mpa_sum / samples,
            gas_temp_k,
            net_ejected_molecules: self.net_ejected_molecules,
            throughput_mol_per_ns,
        }
    }

    /// Emits live GPU-renderable world-space spheres for every site of every working-fluid molecule.
    #[must_use]
    pub fn render_sites(&self) -> Vec<FluidSiteRender> {
        let mut out = Vec::with_capacity(self.molecules.len() * 3);
        for m in &self.molecules {
            let tpl = m.species.site_template();
            for (i, s) in tpl.iter().take(m.n_sites).enumerate() {
                let p = m.world_sites_a[i];
                out.push(FluidSiteRender {
                    pos_a: [p.x as f32, p.y as f32, p.z as f32],
                    radius_a: s.vis_radius_a,
                    color_rgb: s.rgb,
                });
            }
        }
        out
    }

    /// Emits `(species, com_world_angstrom)` for every active working-fluid molecule.
    #[must_use]
    pub fn molecule_positions(&self) -> Vec<(FluidSpecies, [f64; 3])> {
        self.molecules
            .iter()
            .map(|m| {
                let p = m.x_m / ANGSTROM_TO_M;
                (m.species, [p.x, p.y, p.z])
            })
            .collect()
    }

    /// Returns whether any active molecule contains polyatomic rotational DOFs (`dof_count > 3`).
    #[must_use]
    pub fn has_polyatomic(&self) -> bool {
        self.molecules.iter().any(|m| m.dof_count > 3)
    }

    /// Returns whether every molecule state is finite.
    #[must_use]
    pub fn all_finite(&self) -> bool {
        self.molecules.iter().all(|m| {
            m.x_m.is_finite() && m.p_lin.is_finite() && m.l_body.is_finite() && m.q_rot.is_finite()
        })
    }
}

/// Exact `C¹`-smooth shifted-force Lennard-Jones 12-6 with `C¹` linear-tangent soft core below
/// `0.55 σ` so extreme compressions stay strictly conservative and finite. Returns `(U_eV, F_r / r)`.
#[inline]
fn shifted_force_lj_soft_r2(r2: f64, sigma: f64, eps: f64, r_cut: f64) -> (f64, f64) {
    let r = r2.sqrt();
    if r >= r_cut {
        return (0.0, 0.0);
    }
    let sr_c = sigma / r_cut;
    let sr_c2 = sr_c * sr_c;
    let sr_c6 = sr_c2 * sr_c2 * sr_c2;
    let sr_c12 = sr_c6 * sr_c6;
    let u_c = 4.0 * eps * (sr_c12 - sr_c6);
    let f_c = (24.0 * eps / r_cut) * (2.0 * sr_c12 - sr_c6);

    let r_min = 0.55 * sigma;
    if r >= r_min {
        let inv_r = 1.0 / r;
        let sr = sigma * inv_r;
        let sr2 = sr * sr;
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let u_raw = 4.0 * eps * (sr12 - sr6);
        let f_raw = (24.0 * eps * inv_r) * (2.0 * sr12 - sr6);
        let u_sf = u_raw - u_c + f_c * (r - r_cut);
        let f_sf = f_raw - f_c;
        (u_sf, f_sf * inv_r)
    } else {
        // C1 linear-force continuation below `r_min` (finite repulsive core, exact `-dU/dr = F`).
        let inv_rm = 1.0 / r_min;
        let sr = sigma * inv_rm;
        let sr2 = sr * sr;
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let u_rm = 4.0 * eps * (sr12 - sr6) - u_c + f_c * (r_min - r_cut);
        let f_rm = (24.0 * eps * inv_rm) * (2.0 * sr12 - sr6) - f_c;
        let dr = r_min - r;
        let u = u_rm + f_rm * dr;
        (u, f_rm / r.max(1.0e-6))
    }
}

/// Exact `C¹`-smooth Fennell–Gezelter Wolf/DSF unit-charge Coulomb kernel `(U_eV, F_r / r)`.
#[inline]
fn wolf_dsf_r2(r2: f64, r_cut: f64) -> (f64, f64) {
    let r = r2.sqrt();
    if r >= r_cut {
        return (0.0, 0.0);
    }
    let alpha = WOLF_ALPHA_INV_A;
    let two_a_inv_sqrt_pi = 2.0 * alpha / std::f64::consts::PI.sqrt();
    let erfc_r = erfc_approx(alpha * r);
    let erfc_c = erfc_approx(alpha * r_cut);
    let exp_r = (-alpha * alpha * r * r).exp();
    let exp_c = (-alpha * alpha * r_cut * r_cut).exp();
    let v_r = erfc_r / r;
    let v_c = erfc_c / r_cut;
    let f_r = erfc_r / r2 + two_a_inv_sqrt_pi * exp_r / r;
    let f_c = erfc_c / (r_cut * r_cut) + two_a_inv_sqrt_pi * exp_c / r_cut;
    let u = COULOMB_EV_A * (v_r - v_c + f_c * (r - r_cut));
    let f = COULOMB_EV_A * (f_r - f_c);
    (u, f / r)
}

/// Abramowitz & Stegun 7.1.26 rational approximation for `erfc(x)` (`< 1.5e-7` error, `wasm32`-safe).
#[inline]
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let res = poly * (-ax * ax).exp();
    if x >= 0.0 { res } else { 2.0 - res }
}

/// Smooth quadratic confining wall (`k = 2.0 eV/Å² ≈ 32 N/m`, matching real vdW wall stiffness)
/// for standalone `enforce_volume_walls` cavities.
#[inline]
fn eval_volume_containment_ev(p: DVec3, vol: &FluidVolumeSpec) -> (f64, DVec3) {
    let k = 2.0_f64;
    let mut u = 0.0_f64;
    let mut f = DVec3::ZERO;
    match *vol {
        FluidVolumeSpec::Box { min_a, max_a } => {
            if p.x < min_a[0] {
                let d = min_a[0] - p.x;
                u += 0.5 * k * d * d;
                f.x += k * d;
            } else if p.x > max_a[0] {
                let d = p.x - max_a[0];
                u += 0.5 * k * d * d;
                f.x -= k * d;
            }
            if p.y < min_a[1] {
                let d = min_a[1] - p.y;
                u += 0.5 * k * d * d;
                f.y += k * d;
            } else if p.y > max_a[1] {
                let d = p.y - max_a[1];
                u += 0.5 * k * d * d;
                f.y -= k * d;
            }
            if p.z < min_a[2] {
                let d = min_a[2] - p.z;
                u += 0.5 * k * d * d;
                f.z += k * d;
            } else if p.z > max_a[2] {
                let d = p.z - max_a[2];
                u += 0.5 * k * d * d;
                f.z -= k * d;
            }
        }
        FluidVolumeSpec::Cylinder {
            center_a,
            axis,
            radius_a,
            half_length_a,
        } => {
            let rel = p - DVec3::from_array(center_a);
            let a = DVec3::from_array(axis).normalize_or(DVec3::Z);
            let z = rel.dot(a);
            if z < -half_length_a {
                let d = -half_length_a - z;
                u += 0.5 * k * d * d;
                f += a * (k * d);
            } else if z > half_length_a {
                let d = z - half_length_a;
                u += 0.5 * k * d * d;
                f -= a * (k * d);
            }
            let r_vec = rel - a * z;
            let r = r_vec.length();
            if r > radius_a && r > 1.0e-8 {
                let d = r - radius_a;
                u += 0.5 * k * d * d;
                f -= (r_vec / r) * (k * d);
            }
        }
    }
    (u, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_and_ch4_64_molecules_reproduce_ideal_vdw_wall_pressure_and_conserve_nve() {
        let asm = Assembly::new("cavity");
        // 32 × 32 × 32 Å cavity (`V = 32.768 nm³`) with 64 molecules at 300 K:
        // Ideal gas pressure P_ideal = N k_B T / V = 64 * 1.380649e-23 * 300 / 3.2768e-26 = 8.089 MPa.
        for species in [FluidSpecies::Ne, FluidSpecies::Ch4] {
            let zone = FluidZoneSpec {
                name: format!("300 K {} Cavity", species.formula()),
                species,
                molecule_count: 64,
                target_pressure_mpa: None,
                volume: FluidVolumeSpec::Box {
                    min_a: [-16.0, -16.0, -16.0],
                    max_a: [16.0, 16.0, 16.0],
                },
                temperature_k: 300.0,
                port_plane: None,
                enforce_volume_walls: true,
                seed: 2026,
            };
            let mut eng = FluidEngine::from_assembly(&asm, 1, &[false], &[zone]);
            assert_eq!(eng.molecule_count(), 64);

            let states = [PartSpatialState::default()];
            let dt_s = 1.0e-15; // 1.0 fs symplectic NVE (resolves 2 THz CH4 rotation cleanly)
            let e0 = eng.kinetic_energy_j() + eng.potential_energy_j();
            let mut max_rel_drift = 0.0_f64;

            for step in 0..10_000 {
                eng.kick_b(0.5 * dt_s);
                eng.drift_a(dt_s);
                let _ = eng.evaluate_forces(&states);
                eng.kick_b(0.5 * dt_s);
                if step >= 1_000 {
                    eng.record_step_telemetry(dt_s);
                }
                let e_now = eng.kinetic_energy_j() + eng.potential_energy_j();
                let rel = (e_now - e0).abs() / e0.abs().max(1.0e-22);
                max_rel_drift = max_rel_drift.max(rel);
            }

            let tel = eng.telemetry();
            let p_ideal_mpa =
                (64.0 * BOLTZMANN_J_PER_K * tel.gas_temp_k / (32.768 * 1.0e-27)) * 1.0e-6;
            let rel_virial_err = (tel.mean_virial_pressure_mpa - p_ideal_mpa).abs() / p_ideal_mpa;
            let rel_wall_err = (tel.mean_wall_pressure_mpa - p_ideal_mpa).abs() / p_ideal_mpa;
            eprintln!(
                "Fluid {} (64 mol, 300 K NVE): drift={max_rel_drift:.2e} | P_virial={:.2} MPa, P_wall={:.2} MPa vs P_ideal={:.2} MPa (err {:.1}% / {:.1}%)",
                species.formula(),
                tel.mean_virial_pressure_mpa,
                tel.mean_wall_pressure_mpa,
                p_ideal_mpa,
                rel_virial_err * 100.0,
                rel_wall_err * 100.0
            );
            assert!(
                max_rel_drift < 1.0e-4,
                "{}: NVE energy drift must be < 1e-4, got {:.3e}",
                species.formula(),
                max_rel_drift
            );
            assert!(
                rel_virial_err < 0.10,
                "{}: virial pressure {:.2} MPa vs ideal {:.2} MPa (err {:.1}%)",
                species.formula(),
                tel.mean_virial_pressure_mpa,
                p_ideal_mpa,
                rel_virial_err * 100.0
            );
            assert!(
                rel_wall_err < 0.10,
                "{}: wall-collision pressure {:.2} MPa vs ideal {:.2} MPa (err {:.1}%)",
                species.formula(),
                tel.mean_wall_pressure_mpa,
                p_ideal_mpa,
                rel_wall_err * 100.0
            );
        }
    }

    #[test]
    fn atmospheric_co2_n2_o2_species_conserve_5dof_nve_and_match_eos() {
        for (raw, expected) in [
            ("CO2", FluidSpecies::Co2),
            ("carbon_dioxide", FluidSpecies::Co2),
            ("N2", FluidSpecies::N2),
            ("nitrogen", FluidSpecies::N2),
            ("O2", FluidSpecies::O2),
            ("oxygen", FluidSpecies::O2),
        ] {
            assert_eq!(FluidSpecies::from_name(raw), Some(expected));
            assert_eq!(FluidSpecies::from_name(expected.slug()), Some(expected));
        }

        // Verify exact neutrality and nonzero quadrupole charges on CO2.
        let co2_q_sum: f64 = FluidSpecies::Co2
            .site_template()
            .iter()
            .map(|s| s.charge_e)
            .sum();
        assert!(
            co2_q_sum.abs() < 1.0e-12,
            "CO2 must be electrically neutral"
        );
        assert!(
            FluidSpecies::Co2
                .site_template()
                .iter()
                .any(|s| s.charge_e.abs() > 0.5),
            "CO2 must carry explicit quadrupole partial charges"
        );

        let asm = Assembly::new("air_cavity");
        // Larger 36 × 36 × 36 Å cavity (`V = 46.656 nm³`) with 48 linear molecules at 300 K
        // (`P_ideal ≈ 4.26 MPa`, low enough for clean ideal-gas comparison even with CO2 quadrupole).
        for species in [FluidSpecies::Co2, FluidSpecies::N2, FluidSpecies::O2] {
            let zone = FluidZoneSpec {
                name: format!("300 K {} Cavity", species.formula()),
                species,
                molecule_count: 48,
                target_pressure_mpa: None,
                volume: FluidVolumeSpec::Box {
                    min_a: [-18.0, -18.0, -18.0],
                    max_a: [18.0, 18.0, 18.0],
                },
                temperature_k: 300.0,
                port_plane: None,
                enforce_volume_walls: true,
                seed: 2027,
            };
            let mut eng = FluidEngine::from_assembly(&asm, 1, &[false], &[zone]);
            assert_eq!(eng.molecule_count(), 48);
            assert!(
                eng.molecules.iter().all(|m| m.dof_count == 5),
                "{} is linear and must have exactly 5 active DOFs",
                species.formula()
            );

            let states = [PartSpatialState::default()];
            let dt_s = 1.0e-15;
            let e0 = eng.kinetic_energy_j() + eng.potential_energy_j();
            let mut max_rel_drift = 0.0_f64;

            for step in 0..8_000 {
                eng.kick_b(0.5 * dt_s);
                eng.drift_a(dt_s);
                let _ = eng.evaluate_forces(&states);
                eng.kick_b(0.5 * dt_s);
                if step >= 1_000 {
                    eng.record_step_telemetry(dt_s);
                }
                let e_now = eng.kinetic_energy_j() + eng.potential_energy_j();
                let rel = (e_now - e0).abs() / e0.abs().max(1.0e-22);
                max_rel_drift = max_rel_drift.max(rel);
            }

            let tel = eng.telemetry();
            let p_ideal_mpa =
                (48.0 * BOLTZMANN_J_PER_K * tel.gas_temp_k / (46.656 * 1.0e-27)) * 1.0e-6;
            let rel_virial_err = (tel.mean_virial_pressure_mpa - p_ideal_mpa).abs() / p_ideal_mpa;
            let rel_wall_err = (tel.mean_wall_pressure_mpa - p_ideal_mpa).abs() / p_ideal_mpa;
            eprintln!(
                "Fluid {} (48 mol, 5-DOF 300 K NVE): drift={max_rel_drift:.2e} | P_virial={:.2} MPa, P_wall={:.2} MPa vs P_ideal={:.2} MPa (err {:.1}% / {:.1}%)",
                species.formula(),
                tel.mean_virial_pressure_mpa,
                tel.mean_wall_pressure_mpa,
                p_ideal_mpa,
                rel_virial_err * 100.0,
                rel_wall_err * 100.0
            );
            assert!(
                max_rel_drift < 1.0e-4,
                "{}: 5-DOF NVE energy drift must be < 1e-4, got {:.3e}",
                species.formula(),
                max_rel_drift
            );
            assert!(
                rel_virial_err < 0.15,
                "{}: virial pressure {:.2} MPa vs ideal {:.2} MPa (err {:.1}%)",
                species.formula(),
                tel.mean_virial_pressure_mpa,
                p_ideal_mpa,
                rel_virial_err * 100.0
            );
            assert!(
                rel_wall_err < 0.15,
                "{}: wall pressure {:.2} MPa vs ideal {:.2} MPa (err {:.1}%)",
                species.formula(),
                tel.mean_wall_pressure_mpa,
                p_ideal_mpa,
                rel_wall_err * 100.0
            );
        }
    }
}

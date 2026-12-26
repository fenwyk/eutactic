//! Multi-part mechanical assemblies and kinematic mate definitions.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::element::Atom;
use crate::lattice::RigidTransform;
use crate::volume::Aabb;

/// Metadata for a single covalent subassembly (e.g. bearing housing, CNT shaft, flexure link).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartMeta {
    /// Unique part identifier matching [`Atom::part_id`].
    pub id: u16,
    /// Plain-language display name shown in the assembly tree and DRC table.
    pub name: String,
    /// Human-readable crystal or nanotube summary (e.g. `"Cubic diamond (H-passivated)"`).
    pub material_summary: String,
    /// Whether the part is currently visible in the 3D viewport.
    pub visible: bool,
    /// Whether the part is pinned / anchored during relaxation or actuation.
    pub frozen: bool,
}

/// Kinematic degree-of-freedom mate linking a movable subassembly to the assembly frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KinematicMate {
    /// Rigidly anchored part (0 DOF).
    Fixed {
        /// Plain-language mate name.
        name: String,
        /// Part index controlled by this mate.
        part_id: u16,
    },
    /// Rotational joint (1 rotational DOF: angle in degrees).
    Revolute {
        /// Plain-language mate name (e.g. `"Shaft rotation"`).
        name: String,
        /// Movable part index.
        part_id: u16,
        /// Point on the rotation axis in Ångströms.
        axis_origin: DVec3,
        /// Unit rotation axis vector.
        axis_dir: DVec3,
        /// Current angle in degrees.
        angle_deg: f64,
        /// Minimum allowed angle in degrees.
        min_deg: f64,
        /// Maximum allowed angle in degrees.
        max_deg: f64,
    },
    /// Linear sliding joint (1 translational DOF: stroke in Ångströms).
    Prismatic {
        /// Plain-language mate name (e.g. `"Telescoping stroke"`).
        name: String,
        /// Movable part index.
        part_id: u16,
        /// Unit translation axis vector.
        axis_dir: DVec3,
        /// Current displacement in Ångströms.
        offset_angstrom: f64,
        /// Minimum displacement in Ångströms.
        min_angstrom: f64,
        /// Maximum displacement in Ångströms.
        max_angstrom: f64,
    },
    /// Coupled screw joint (1 helical DOF: turns).
    Helical {
        /// Plain-language mate name.
        name: String,
        /// Movable part index.
        part_id: u16,
        /// Point on the screw axis in Ångströms.
        axis_origin: DVec3,
        /// Unit screw axis vector.
        axis_dir: DVec3,
        /// Axial advance per full revolution in Ångströms.
        pitch_angstrom: f64,
        /// Current revolution count.
        turns: f64,
        /// Minimum revolutions.
        min_turns: f64,
        /// Maximum revolutions.
        max_turns: f64,
    },
}

impl KinematicMate {
    /// Human-readable mate name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Fixed { name, .. }
            | Self::Revolute { name, .. }
            | Self::Prismatic { name, .. }
            | Self::Helical { name, .. } => name,
        }
    }

    /// Target part index controlled by this mate.
    #[must_use]
    pub const fn part_id(&self) -> u16 {
        match self {
            Self::Fixed { part_id, .. }
            | Self::Revolute { part_id, .. }
            | Self::Prismatic { part_id, .. }
            | Self::Helical { part_id, .. } => *part_id,
        }
    }

    /// Computes the rigid transform induced by this mate's current coordinate.
    #[must_use]
    pub fn rigid_transform(&self) -> RigidTransform {
        match self {
            Self::Fixed { .. } => RigidTransform::IDENTITY,
            Self::Revolute {
                axis_origin,
                axis_dir,
                angle_deg,
                ..
            } => {
                let rot =
                    DQuat::from_axis_angle(axis_dir.normalize_or(DVec3::Z), angle_deg.to_radians());
                let translation = *axis_origin - rot * (*axis_origin);
                RigidTransform {
                    translation,
                    rotation: rot,
                }
            }
            Self::Prismatic {
                axis_dir,
                offset_angstrom,
                ..
            } => RigidTransform {
                translation: axis_dir.normalize_or(DVec3::Z) * (*offset_angstrom),
                rotation: DQuat::IDENTITY,
            },
            Self::Helical {
                axis_origin,
                axis_dir,
                pitch_angstrom,
                turns,
                ..
            } => {
                let axis = axis_dir.normalize_or(DVec3::Z);
                let rot = DQuat::from_axis_angle(axis, turns * std::f64::consts::TAU);
                let translation =
                    *axis_origin - rot * (*axis_origin) + axis * (turns * pitch_angstrom);
                RigidTransform {
                    translation,
                    rotation: rot,
                }
            }
        }
    }

    /// Returns `(value, min, max, unit_label)` for movable mates, or `None` for `Fixed`.
    #[must_use]
    pub const fn scalar_range(&self) -> Option<(f64, f64, f64, &'static str)> {
        match self {
            Self::Fixed { .. } => None,
            Self::Revolute {
                angle_deg,
                min_deg,
                max_deg,
                ..
            } => Some((*angle_deg, *min_deg, *max_deg, "°")),
            Self::Prismatic {
                offset_angstrom,
                min_angstrom,
                max_angstrom,
                ..
            } => Some((*offset_angstrom, *min_angstrom, *max_angstrom, "Å")),
            Self::Helical {
                turns,
                min_turns,
                max_turns,
                ..
            } => Some((*turns, *min_turns, *max_turns, "rev")),
        }
    }

    /// Updates the mate's scalar coordinate clamped to its range.
    pub fn set_scalar(&mut self, value: f64) {
        match self {
            Self::Fixed { .. } => {}
            Self::Revolute {
                angle_deg,
                min_deg,
                max_deg,
                ..
            } => *angle_deg = value.clamp(*min_deg, *max_deg),
            Self::Prismatic {
                offset_angstrom,
                min_angstrom,
                max_angstrom,
                ..
            } => *offset_angstrom = value.clamp(*min_angstrom, *max_angstrom),
            Self::Helical {
                turns,
                min_turns,
                max_turns,
                ..
            } => *turns = value.clamp(*min_turns, *max_turns),
        }
    }
}

/// Complete multi-part atomistic assembly with kinematic mates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assembly {
    /// Assembly display title.
    pub name: String,
    /// Ordered list of subassemblies.
    pub parts: Vec<PartMeta>,
    /// Kinematic mates controlling movable parts.
    pub mates: Vec<KinematicMate>,
    /// Flat array of 64-byte atoms across all parts.
    pub atoms: Vec<Atom>,
    /// Next free deterministic `stable_id`.
    pub next_stable_id: u32,
}

impl Assembly {
    /// Creates an empty named assembly.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            parts: Vec::new(),
            mates: Vec::new(),
            atoms: Vec::new(),
            next_stable_id: 1,
        }
    }

    /// Computes posed world-space coordinates (`Å`) for every atom under active mates.
    #[must_use]
    pub fn posed_positions(&self) -> Vec<DVec3> {
        let max_part = self
            .parts
            .iter()
            .map(|p| usize::from(p.id))
            .max()
            .unwrap_or(0);
        let mut transforms = vec![RigidTransform::IDENTITY; max_part + 1];
        for mate in &self.mates {
            if let Some(slot) = transforms.get_mut(usize::from(mate.part_id())) {
                *slot = mate.rigid_transform().compose(*slot);
            }
        }

        self.atoms
            .iter()
            .map(|atom| {
                let xform = transforms
                    .get(usize::from(atom.part_id))
                    .copied()
                    .unwrap_or(RigidTransform::IDENTITY);
                xform.transform_point(atom.position())
            })
            .collect()
    }

    /// Returns the world-space bounding box of the posed assembly, or `None` if empty.
    #[must_use]
    pub fn posed_bounds(&self) -> Option<Aabb> {
        if self.atoms.is_empty() {
            return None;
        }
        let positions = self.posed_positions();
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for p in positions {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Aabb::new(min, max))
    }

    /// Counts how many atoms belong to `part_id`.
    #[must_use]
    pub fn part_atom_count(&self, part_id: u16) -> usize {
        self.atoms.iter().filter(|a| a.part_id == part_id).count()
    }

    /// Looks up a part's plain-language display name.
    #[must_use]
    pub fn part_name(&self, part_id: u16) -> &str {
        self.parts
            .iter()
            .find(|p| p.id == part_id)
            .map_or("Part", |p| p.name.as_str())
    }
}

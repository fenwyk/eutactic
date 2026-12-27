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

/// Kinematic ratio coupling driving `follower_mate_idx = ratio * driver_mate_idx` (e.g. gear trains).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MateCoupling {
    /// Index into [`Assembly::mates`] of the driving mate.
    pub driver_mate_idx: usize,
    /// Index into [`Assembly::mates`] of the coupled follower mate.
    pub follower_mate_idx: usize,
    /// Scalar transmission ratio (`follower_value = driver_value * ratio`, e.g. `-0.5` for 2:1 counter-rotation).
    pub ratio: f64,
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
    /// Optional lockstep kinematic couplings between mates (e.g. geared ratios).
    #[serde(default)]
    pub mate_couplings: Vec<MateCoupling>,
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
            mate_couplings: Vec::new(),
            atoms: Vec::new(),
            next_stable_id: 1,
        }
    }

    /// Sets `mates[mate_idx]` to `value` and propagates any declared [`MateCoupling`] gear ratios.
    pub fn set_mate_scalar(&mut self, mate_idx: usize, value: f64) {
        if let Some(m) = self.mates.get_mut(mate_idx) {
            m.set_scalar(value);
        }
        let actual = self
            .mates
            .get(mate_idx)
            .and_then(KinematicMate::scalar_range)
            .map_or(value, |(v, _, _, _)| v);
        let couplings: Vec<(usize, f64)> = self
            .mate_couplings
            .iter()
            .filter(|c| c.driver_mate_idx == mate_idx)
            .map(|c| (c.follower_mate_idx, c.ratio))
            .collect();
        for (follower_idx, ratio) in couplings {
            if follower_idx != mate_idx
                && let Some(follower) = self.mates.get_mut(follower_idx)
            {
                follower.set_scalar(actual * ratio);
            }
        }
    }

    /// Computes composed per-part rigid transforms under active kinematic mates.
    #[must_use]
    pub fn part_rigid_transforms(&self) -> Vec<RigidTransform> {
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
        transforms
    }

    /// Computes posed world-space coordinates (`Å`) for a single atom without allocating a full vector.
    #[must_use]
    pub fn posed_atom_position(&self, atom_idx: usize) -> Option<DVec3> {
        let atom = self.atoms.get(atom_idx)?;
        let mut xform = RigidTransform::IDENTITY;
        for mate in &self.mates {
            if mate.part_id() == atom.part_id {
                xform = mate.rigid_transform().compose(xform);
            }
        }
        Some(xform.transform_point(atom.position()))
    }

    /// Computes posed world-space coordinates (`Å`) for every atom under active mates.
    #[must_use]
    pub fn posed_positions(&self) -> Vec<DVec3> {
        let transforms = self.part_rigid_transforms();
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
        let transforms = self.part_rigid_transforms();
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for atom in &self.atoms {
            let xform = transforms
                .get(usize::from(atom.part_id))
                .copied()
                .unwrap_or(RigidTransform::IDENTITY);
            let p = xform.transform_point(atom.position());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Element, Hybridization};

    #[test]
    fn rigid_transform_inverse_and_posed_atom_position_match_posed_positions() {
        let mut asm = Assembly::new("Pose Helper Test");
        asm.parts.push(PartMeta {
            id: 0,
            name: "Housing".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: true,
        });
        asm.parts.push(PartMeta {
            id: 1,
            name: "Wheel".to_string(),
            material_summary: "C".to_string(),
            visible: true,
            frozen: false,
        });
        asm.atoms.push(Atom::new(
            [1.0, 2.0, 3.0],
            Element::C,
            Hybridization::Sp3,
            0,
            1,
        ));
        asm.atoms.push(Atom::new(
            [4.0, 1.5, -2.0],
            Element::C,
            Hybridization::Sp3,
            1,
            2,
        ));
        asm.mates.push(KinematicMate::Revolute {
            name: "Wheel rotation".to_string(),
            part_id: 1,
            axis_origin: DVec3::new(1.0, -0.5, 0.0),
            axis_dir: DVec3::Z,
            angle_deg: 53.5,
            min_deg: 0.0,
            max_deg: 360.0,
        });

        let tfs = asm.part_rigid_transforms();
        assert_eq!(tfs.len(), 2);
        let round_trip = tfs[1].compose(tfs[1].inverse());
        let p = DVec3::new(4.0, 1.5, -2.0);
        assert!(round_trip.transform_point(p).distance(p) < 1e-11);

        let all = asm.posed_positions();
        for (i, expected) in all.iter().enumerate() {
            let single = asm.posed_atom_position(i).expect("atom exists");
            assert!(single.distance(*expected) < 1e-12);
        }
        assert!(asm.posed_atom_position(99).is_none());
    }
}

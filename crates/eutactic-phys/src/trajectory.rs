//! Round-trip molecular trajectory importer (`LAMMPS text dump` + multi-frame `Extended XYZ`),
//! FIRE relaxation frame storage, per-frame RMSD structural diffing, and per-atom thermal RMS jitter.

use eutactic_core::{BondDiff, Element, diff_dynamic_bonds, infer_dynamic_bonds};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned while parsing external trajectory files.
#[derive(Debug, Error)]
pub enum TrajectoryError {
    /// Input text contained zero valid frames.
    #[error("No trajectory frames were found in the input file.")]
    EmptyTrajectory,
    /// Malformed header or coordinate line.
    #[error("Trajectory parse error on line {line}: {message}")]
    Parse {
        /// 1-based line number.
        line: usize,
        /// Human-readable parse error.
        message: String,
    },
    /// Frame atom counts were inconsistent across frames.
    #[error("Frame {frame} has {got} atoms, expected {expected} to match frame 0.")]
    AtomCountMismatch {
        /// 0-based frame index.
        frame: usize,
        /// Atom count in this frame.
        got: usize,
        /// Atom count in frame 0.
        expected: usize,
    },
}

/// Single coordinate snapshot in a molecular trajectory.
#[derive(Debug, Clone)]
pub struct TrajectoryFrame {
    /// Simulation step or frame index.
    pub step: u64,
    /// Optional potential energy (`eV`) or caption metadata.
    pub energy_ev: Option<f64>,
    /// Atomic positions in Ångströms (`Å`), aligned with frame 0 atom ordering.
    pub positions: Vec<DVec3>,
    /// Centroid-aligned RMSD against frame 0 in Ångströms (`Å`).
    pub rmsd_angstrom: f64,
}

/// Multi-frame trajectory with precomputed structural diffing and thermal jitter envelopes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectorySummary {
    /// Source label (filename or `"FIRE Relaxation"`).
    pub source: String,
    /// Total frame count.
    pub frame_count: usize,
    /// Atoms per frame.
    pub atom_count: usize,
    /// Final frame RMSD vs. frame 0 in Ångströms (`Å`).
    pub final_rmsd_angstrom: f64,
    /// Peak per-atom RMS positional jitter across the trajectory in Ångströms (`Å`).
    pub max_atom_jitter_angstrom: f64,
    /// Mean per-atom RMS positional jitter across all atoms in Ångströms (`Å`).
    pub mean_atom_jitter_angstrom: f64,
}

/// Complete in-memory trajectory ready for workbench timeline scrubbing and thermal-jitter lensing.
#[derive(Debug, Clone)]
pub struct Trajectory {
    /// Source label (e.g. filename or `"FIRE Relaxation"`).
    pub source: String,
    /// Ordered trajectory frames.
    pub frames: Vec<TrajectoryFrame>,
    /// Per-atom RMS positional fluctuation around each atom's mean trajectory position (`Å`).
    pub per_atom_rms_jitter_angstrom: Vec<f32>,
    /// Peak per-atom RMS jitter (`Å`).
    pub max_atom_jitter_angstrom: f64,
    /// Mean per-atom RMS jitter (`Å`).
    pub mean_atom_jitter_angstrom: f64,
}

impl Trajectory {
    /// Constructs a [`Trajectory`] from raw `(step, energy_ev, positions)` frames and computes
    /// centroid-aligned per-frame RMSD and per-atom RMS jitter envelopes.
    pub fn from_frames(
        source: impl Into<String>,
        raw_frames: Vec<(u64, Option<f64>, Vec<DVec3>)>,
    ) -> Result<Self, TrajectoryError> {
        let Some(first) = raw_frames.first() else {
            return Err(TrajectoryError::EmptyTrajectory);
        };
        let n_atoms = first.2.len();
        let ref_pos = first.2.clone();
        let ref_com = centroid(&ref_pos);

        let mut frames = Vec::with_capacity(raw_frames.len());
        let mut mean_pos = vec![DVec3::ZERO; n_atoms];

        for (fi, (step, energy_ev, positions)) in raw_frames.into_iter().enumerate() {
            if positions.len() != n_atoms {
                return Err(TrajectoryError::AtomCountMismatch {
                    frame: fi,
                    got: positions.len(),
                    expected: n_atoms,
                });
            }
            let com = centroid(&positions);
            let mut sum_sq = 0.0_f64;
            for (i, (&p, &r)) in positions.iter().zip(ref_pos.iter()).enumerate() {
                let dp = (p - com) - (r - ref_com);
                sum_sq += dp.length_squared();
                if let Some(m) = mean_pos.get_mut(i) {
                    *m += p;
                }
            }
            let rmsd = if n_atoms > 0 {
                (sum_sq / n_atoms as f64).sqrt()
            } else {
                0.0
            };
            frames.push(TrajectoryFrame {
                step,
                energy_ev,
                positions,
                rmsd_angstrom: rmsd,
            });
        }

        let inv_f = 1.0 / (frames.len().max(1) as f64);
        for m in &mut mean_pos {
            *m *= inv_f;
        }

        let mut var_acc = vec![0.0_f64; n_atoms];
        for frame in &frames {
            for (i, (&p, &m)) in frame.positions.iter().zip(mean_pos.iter()).enumerate() {
                if let Some(v) = var_acc.get_mut(i) {
                    *v += (p - m).length_squared();
                }
            }
        }

        let mut max_j = 0.0_f64;
        let mut sum_j = 0.0_f64;
        let mut per_atom_rms_jitter_angstrom = Vec::with_capacity(n_atoms);
        for v in var_acc {
            let rms = (v * inv_f).sqrt();
            max_j = max_j.max(rms);
            sum_j += rms;
            per_atom_rms_jitter_angstrom.push(rms as f32);
        }
        let mean_j = if n_atoms > 0 {
            sum_j / (n_atoms as f64)
        } else {
            0.0
        };

        Ok(Self {
            source: source.into(),
            frames,
            per_atom_rms_jitter_angstrom,
            max_atom_jitter_angstrom: max_j,
            mean_atom_jitter_angstrom: mean_j,
        })
    }

    /// Returns a compact summary suitable for CLI/JSON reports.
    #[must_use]
    pub fn summary(&self) -> TrajectorySummary {
        TrajectorySummary {
            source: self.source.clone(),
            frame_count: self.frames.len(),
            atom_count: self.frames.first().map_or(0, |f| f.positions.len()),
            final_rmsd_angstrom: self.frames.last().map_or(0.0, |f| f.rmsd_angstrom),
            max_atom_jitter_angstrom: self.max_atom_jitter_angstrom,
            mean_atom_jitter_angstrom: self.mean_atom_jitter_angstrom,
        }
    }

    /// Computes dynamic per-frame covalent bond diffs against frame 0 using `elements`.
    #[must_use]
    pub fn analyze_dynamic_bonds(&self, elements: &[Element], bond_scale: f64) -> Vec<BondDiff> {
        let Some(first) = self.frames.first() else {
            return Vec::new();
        };
        let ref_bonds = infer_dynamic_bonds(elements, &first.positions, bond_scale);
        self.frames
            .iter()
            .map(|f| {
                let cur = infer_dynamic_bonds(elements, &f.positions, bond_scale);
                diff_dynamic_bonds(&ref_bonds, &cur)
            })
            .collect()
    }
}

/// Auto-detects format (`LAMMPS text dump` vs. multi-frame `Extended XYZ`) and parses a trajectory.
pub fn parse_trajectory_auto(
    source: impl Into<String>,
    text: &str,
) -> Result<Trajectory, TrajectoryError> {
    let first_non_empty = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if first_non_empty.starts_with("ITEM: TIMESTEP") {
        parse_lammps_dump(source, text)
    } else {
        parse_extxyz_trajectory(source, text)
    }
}

/// Parses a LAMMPS text dump file (`ITEM: TIMESTEP`, `ITEM: NUMBER OF ATOMS`, `ITEM: BOX BOUNDS`,
/// `ITEM: ATOMS id ... x y z` / `xu yu zu` / `xs ys zs`).
pub fn parse_lammps_dump(
    source: impl Into<String>,
    text: &str,
) -> Result<Trajectory, TrajectoryError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0usize;
    let mut raw_frames = Vec::new();

    while idx < lines.len() {
        let line = lines.get(idx).copied().unwrap_or("").trim();
        if line.is_empty() {
            idx += 1;
            continue;
        }
        if !line.starts_with("ITEM: TIMESTEP") {
            return Err(TrajectoryError::Parse {
                line: idx + 1,
                message: format!("expected 'ITEM: TIMESTEP', found '{line}'"),
            });
        }
        idx += 1;
        let step: u64 = lines
            .get(idx)
            .copied()
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| TrajectoryError::Parse {
                line: idx + 1,
                message: "invalid timestep integer".to_string(),
            })?;
        idx += 1;

        if !lines
            .get(idx)
            .copied()
            .unwrap_or("")
            .trim()
            .starts_with("ITEM: NUMBER OF ATOMS")
        {
            return Err(TrajectoryError::Parse {
                line: idx + 1,
                message: "expected 'ITEM: NUMBER OF ATOMS'".to_string(),
            });
        }
        idx += 1;
        let n_atoms: usize = lines
            .get(idx)
            .copied()
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| TrajectoryError::Parse {
                line: idx + 1,
                message: "invalid atom count".to_string(),
            })?;
        idx += 1;

        if !lines
            .get(idx)
            .copied()
            .unwrap_or("")
            .trim()
            .starts_with("ITEM: BOX BOUNDS")
        {
            return Err(TrajectoryError::Parse {
                line: idx + 1,
                message: "expected 'ITEM: BOX BOUNDS'".to_string(),
            });
        }
        idx += 1;
        let mut box_lo = DVec3::ZERO;
        let mut box_hi = DVec3::ONE;
        for axis in 0..3 {
            let b_line = lines.get(idx).copied().unwrap_or("");
            let mut toks = b_line.split_whitespace();
            let lo: f64 = toks.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let hi: f64 = toks.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
            match axis {
                0 => {
                    box_lo.x = lo;
                    box_hi.x = hi;
                }
                1 => {
                    box_lo.y = lo;
                    box_hi.y = hi;
                }
                _ => {
                    box_lo.z = lo;
                    box_hi.z = hi;
                }
            }
            idx += 1;
        }

        let header = lines.get(idx).copied().unwrap_or("").trim();
        let Some(cols_str) = header.strip_prefix("ITEM: ATOMS") else {
            return Err(TrajectoryError::Parse {
                line: idx + 1,
                message: "expected 'ITEM: ATOMS ...'".to_string(),
            });
        };
        idx += 1;
        let cols: Vec<&str> = cols_str.split_whitespace().collect();
        let id_col = cols.iter().position(|&c| c == "id");
        let (x_col, y_col, z_col, scaled) = if let (Some(x), Some(y), Some(z)) = (
            cols.iter().position(|&c| c == "xu"),
            cols.iter().position(|&c| c == "yu"),
            cols.iter().position(|&c| c == "zu"),
        ) {
            (x, y, z, false)
        } else if let (Some(x), Some(y), Some(z)) = (
            cols.iter().position(|&c| c == "x"),
            cols.iter().position(|&c| c == "y"),
            cols.iter().position(|&c| c == "z"),
        ) {
            (x, y, z, false)
        } else if let (Some(x), Some(y), Some(z)) = (
            cols.iter().position(|&c| c == "xs"),
            cols.iter().position(|&c| c == "ys"),
            cols.iter().position(|&c| c == "zs"),
        ) {
            (x, y, z, true)
        } else {
            return Err(TrajectoryError::Parse {
                line: idx,
                message: "ITEM: ATOMS header missing x/y/z (or xu/yu/zu or xs/ys/zs) columns"
                    .to_string(),
            });
        };

        let mut indexed_pos: Vec<(u64, DVec3)> = Vec::with_capacity(n_atoms);
        for a_i in 0..n_atoms {
            let row = lines.get(idx).copied().unwrap_or("");
            let toks: Vec<&str> = row.split_whitespace().collect();
            let atom_id = id_col
                .and_then(|c| toks.get(c))
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(a_i as u64 + 1);
            let parse_col = |c: usize| -> Result<f64, TrajectoryError> {
                toks.get(c)
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or_else(|| TrajectoryError::Parse {
                        line: idx + 1,
                        message: format!("invalid coordinate in column {c}"),
                    })
            };
            let mut p = DVec3::new(parse_col(x_col)?, parse_col(y_col)?, parse_col(z_col)?);
            if scaled {
                p = box_lo + p * (box_hi - box_lo);
            }
            indexed_pos.push((atom_id, p));
            idx += 1;
        }
        indexed_pos.sort_by_key(|&(id, _)| id);
        let positions: Vec<DVec3> = indexed_pos.into_iter().map(|(_, p)| p).collect();
        raw_frames.push((step, None, positions));
    }

    Trajectory::from_frames(source, raw_frames)
}

/// Parses a single- or multi-frame Extended XYZ (`.xyz` / `.extxyz`) file.
pub fn parse_extxyz_trajectory(
    source: impl Into<String>,
    text: &str,
) -> Result<Trajectory, TrajectoryError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0usize;
    let mut raw_frames = Vec::new();
    let mut frame_no = 0u64;

    while idx < lines.len() {
        let line = lines.get(idx).copied().unwrap_or("").trim();
        if line.is_empty() {
            idx += 1;
            continue;
        }
        let n_atoms: usize = line.parse().map_err(|_| TrajectoryError::Parse {
            line: idx + 1,
            message: format!("expected XYZ atom count, found '{line}'"),
        })?;
        idx += 1;
        let comment = lines.get(idx).copied().unwrap_or("");
        let energy_ev = extract_comment_float(comment, "energy=");
        let step = extract_comment_float(comment, "step=")
            .map(|v| v.max(0.0) as u64)
            .unwrap_or(frame_no);
        idx += 1;

        let mut positions = Vec::with_capacity(n_atoms);
        for _ in 0..n_atoms {
            let row = lines.get(idx).copied().unwrap_or("");
            let mut toks = row.split_whitespace();
            let _sym = toks.next();
            let x = toks.next().and_then(|s| s.parse::<f64>().ok());
            let y = toks.next().and_then(|s| s.parse::<f64>().ok());
            let z = toks.next().and_then(|s| s.parse::<f64>().ok());
            let (Some(x), Some(y), Some(z)) = (x, y, z) else {
                return Err(TrajectoryError::Parse {
                    line: idx + 1,
                    message: "expected '<symbol> <x> <y> <z>'".to_string(),
                });
            };
            positions.push(DVec3::new(x, y, z));
            idx += 1;
        }
        raw_frames.push((step, energy_ev, positions));
        frame_no += 1;
    }

    Trajectory::from_frames(source, raw_frames)
}

fn extract_comment_float(comment: &str, key: &str) -> Option<f64> {
    let rest = comment.split(key).nth(1)?;
    let tok = rest.split_whitespace().next()?;
    tok.trim_matches('"').parse::<f64>().ok()
}

fn centroid(pts: &[DVec3]) -> DVec3 {
    if pts.is_empty() {
        return DVec3::ZERO;
    }
    let mut sum = DVec3::ZERO;
    for &p in pts {
        sum += p;
    }
    sum / (pts.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lammps_dump_and_computes_rmsd_and_thermal_jitter() {
        let dump = "\
ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type x y z
2 1 1.54 0.00 0.00
1 1 0.00 0.00 0.00
ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type x y z
1 1 0.10 0.00 0.00
2 1 1.44 0.00 0.00
";
        let traj = parse_trajectory_auto("test.lammpstrj", dump).expect("dump parse");
        assert_eq!(traj.frames.len(), 2);
        assert_eq!(traj.frames[0].step, 0);
        assert_eq!(traj.frames[1].step, 100);
        assert!(traj.frames[0].rmsd_angstrom.abs() < 1e-12);
        // Atom 1 moved +0.10, atom 2 moved -0.10 (zero COM shift) -> exact RMSD = 0.10 Å.
        assert!((traj.frames[1].rmsd_angstrom - 0.10).abs() < 1e-9);
        // Each atom oscillated ±0.05 Å around its mean -> exact RMS jitter = 0.05 Å.
        assert!((traj.max_atom_jitter_angstrom - 0.05).abs() < 1e-9);
    }

    #[test]
    fn parses_multiframe_extxyz_trajectory() {
        let xyz = "\
2
step=0 energy=-10.5
C 0.0 0.0 0.0
H 1.09 0.0 0.0
2
step=10 energy=-11.2
C 0.0 0.0 0.0
H 1.19 0.0 0.0
";
        let traj = parse_trajectory_auto("relax.xyz", xyz).expect("xyz parse");
        assert_eq!(traj.frames.len(), 2);
        assert_eq!(traj.frames[1].step, 10);
        assert_eq!(traj.frames[1].energy_ev, Some(-11.2));
        assert!(traj.frames[1].rmsd_angstrom > 0.04);
    }
}

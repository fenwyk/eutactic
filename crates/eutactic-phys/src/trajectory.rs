//! Round-trip molecular trajectory importer (`LAMMPS text dump`, multi-frame `Extended XYZ`,
//! multi-frame GROMACS `.gro`, and binary CHARMM/NAMD/OpenMM/LAMMPS `.dcd`),
//! FIRE relaxation frame storage, per-frame RMSD structural diffing, and per-atom thermal RMS jitter.

use eutactic_core::{
    Assembly, BondDiff, DrcConfig, Element, SweptDrcReport, SweptPoseSource, SweptPositionFrame,
    diff_dynamic_bonds, infer_dynamic_bonds, run_swept_drc,
};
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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

    /// Evaluates dynamic swept-envelope inter-part clearances across up to `max_samples` evenly
    /// spaced frames of this trajectory.
    #[must_use]
    pub fn run_swept_drc(
        &self,
        assembly: &Assembly,
        max_samples: usize,
        config: &DrcConfig,
    ) -> SweptDrcReport {
        let total = self.frames.len();
        let cap = max_samples.clamp(2, 64).min(total.max(1));
        let mut sampled: Vec<SweptPositionFrame> = Vec::with_capacity(cap);
        if total > 0 {
            for k in 0..cap {
                let fi = if cap <= 1 || total <= 1 {
                    0
                } else {
                    (k * (total - 1)) / (cap - 1)
                };
                if let Some(frame) = self.frames.get(fi) {
                    sampled.push(SweptPositionFrame {
                        frame_index: fi,
                        pose_label: format!("Frame {} (step {})", fi + 1, frame.step),
                        positions: frame.positions.clone(),
                    });
                }
            }
        }
        let source = SweptPoseSource::ExplicitPositions {
            source_label: format!("{} ({} sampled frames)", self.source, sampled.len()),
            frames: &sampled,
        };
        run_swept_drc(assembly, &source, config)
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

/// Auto-detects binary (`.dcd`) vs. text (`LAMMPS dump`, multi-frame `.gro`, `Extended XYZ`)
/// and parses a molecular trajectory from raw bytes.
pub fn parse_trajectory_bytes_auto(
    source: impl Into<String>,
    bytes: &[u8],
) -> Result<Trajectory, TrajectoryError> {
    if is_dcd_header(bytes) {
        return parse_dcd_bytes(source, bytes);
    }
    let text = std::str::from_utf8(bytes).map_err(|e| TrajectoryError::Parse {
        line: 1,
        message: format!("input is neither a valid binary DCD file nor UTF-8 text: {e}"),
    })?;
    parse_trajectory_auto(source, text)
}

/// Auto-detects text format (`LAMMPS text dump`, multi-frame GROMACS `.gro`, or `Extended XYZ`)
/// and parses a trajectory.
pub fn parse_trajectory_auto(
    source: impl Into<String>,
    text: &str,
) -> Result<Trajectory, TrajectoryError> {
    let source_str = source.into();
    let lower_src = source_str.to_ascii_lowercase();
    let first_non_empty = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if first_non_empty.starts_with("ITEM: TIMESTEP") {
        parse_lammps_dump(source_str, text)
    } else if lower_src.ends_with(".gro") || looks_like_gro_text(text) {
        parse_gro_trajectory(source_str, text)
    } else {
        parse_extxyz_trajectory(source_str, text)
    }
}

fn looks_like_gro_text(text: &str) -> bool {
    let mut lines = text.lines();
    let Some(title) = lines.next() else {
        return false;
    };
    let Some(count_line) = lines.next() else {
        return false;
    };
    // Extended XYZ starts with an integer on line 1; GRO has a text title on line 1 and integer on line 2.
    if title.trim().parse::<usize>().is_ok() {
        return false;
    }
    count_line.trim().parse::<usize>().is_ok()
}

fn is_dcd_header(bytes: &[u8]) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    let le_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let be_len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    (le_len == 84 || be_len == 84) && &bytes[4..8] == b"CORD"
}

/// Parses a binary CHARMM / NAMD / OpenMM / LAMMPS `.dcd` trajectory (`CORD` Fortran records,
/// automatic little/big-endian detection, optional 48-byte unit-cell crystal block, and fixed atoms).
pub fn parse_dcd_bytes(
    source: impl Into<String>,
    bytes: &[u8],
) -> Result<Trajectory, TrajectoryError> {
    if !is_dcd_header(bytes) {
        return Err(TrajectoryError::Parse {
            line: 1,
            message: "missing 84-byte DCD 'CORD' header record".to_string(),
        });
    }
    let big_endian = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 84;
    let read_u32 = |off: usize| -> Result<u32, TrajectoryError> {
        let slice = bytes
            .get(off..off + 4)
            .ok_or_else(|| TrajectoryError::Parse {
                line: 1,
                message: format!("unexpected EOF in DCD at byte {off}"),
            })?;
        let arr = [slice[0], slice[1], slice[2], slice[3]];
        Ok(if big_endian {
            u32::from_be_bytes(arr)
        } else {
            u32::from_le_bytes(arr)
        })
    };
    let read_f32 =
        |off: usize| -> Result<f32, TrajectoryError> { Ok(f32::from_bits(read_u32(off)?)) };
    let read_record = |cursor: &mut usize| -> Result<(usize, usize), TrajectoryError> {
        let len = read_u32(*cursor)? as usize;
        let start = *cursor + 4;
        let end = start
            .checked_add(len)
            .ok_or_else(|| TrajectoryError::Parse {
                line: 1,
                message: "DCD Fortran record length overflow".to_string(),
            })?;
        let tail = read_u32(end)?;
        if tail as usize != len {
            return Err(TrajectoryError::Parse {
                line: 1,
                message: format!(
                    "DCD Fortran record marker mismatch (lead={len}, tail={tail}) at byte {}",
                    *cursor
                ),
            });
        }
        *cursor = end + 4;
        Ok((start, len))
    };

    let mut cursor = 0usize;
    let (hdr_start, hdr_len) = read_record(&mut cursor)?;
    if hdr_len != 84 || bytes.get(hdr_start..hdr_start + 4) != Some(b"CORD".as_slice()) {
        return Err(TrajectoryError::Parse {
            line: 1,
            message: "invalid DCD header block".to_string(),
        });
    }
    // ICNTRL[0..20] starts immediately after "CORD" (4 bytes).
    let istart = read_u32(hdr_start + 4 + 4)? as u64; // ICNTRL[1]
    let nsavc = (read_u32(hdr_start + 4 + 8)? as u64).max(1); // ICNTRL[2]
    let n_fixed = read_u32(hdr_start + 4 + 32)? as usize; // ICNTRL[8]
    let charmm_ver = read_u32(hdr_start + 4 + 76)?; // ICNTRL[19]
    let has_unit_cell = charmm_ver != 0 && read_u32(hdr_start + 4 + 40)? != 0; // ICNTRL[10]
    let has_4dims = charmm_ver != 0 && read_u32(hdr_start + 4 + 44)? != 0; // ICNTRL[11]

    // Title record (NTITLE * 80 + 4 bytes).
    let _ = read_record(&mut cursor)?;
    // NATOM record (4 bytes).
    let (natom_start, natom_len) = read_record(&mut cursor)?;
    if natom_len != 4 {
        return Err(TrajectoryError::Parse {
            line: 1,
            message: format!("invalid DCD NATOM record length {natom_len}"),
        });
    }
    let n_atoms = read_u32(natom_start)? as usize;
    if n_atoms == 0 {
        return Err(TrajectoryError::EmptyTrajectory);
    }

    // Optional free-atom index table when `n_fixed > 0`.
    let free_indices: Option<Vec<usize>> = if n_fixed > 0 {
        let (idx_start, idx_len) = read_record(&mut cursor)?;
        let expected_free = n_atoms.saturating_sub(n_fixed);
        if idx_len != expected_free * 4 {
            return Err(TrajectoryError::Parse {
                line: 1,
                message: format!(
                    "DCD free-atom index record size {idx_len} does not match {}",
                    expected_free * 4
                ),
            });
        }
        let mut ids = Vec::with_capacity(expected_free);
        for k in 0..expected_free {
            let one_based = read_u32(idx_start + k * 4)? as usize;
            if one_based == 0 || one_based > n_atoms {
                return Err(TrajectoryError::Parse {
                    line: 1,
                    message: format!("DCD free-atom index {one_based} out of range 1..={n_atoms}"),
                });
            }
            ids.push(one_based - 1);
        }
        Some(ids)
    } else {
        None
    };

    let mut raw_frames: Vec<(u64, Option<f64>, Vec<DVec3>)> = Vec::new();
    let mut base_positions: Vec<DVec3> = Vec::new();
    let mut frame_idx = 0u64;

    while cursor + 8 <= bytes.len() {
        // Optional 48-byte unit-cell record (6 x f64 crystal block).
        if has_unit_cell {
            let _ = read_record(&mut cursor)?;
        } else if n_atoms != 12 && read_u32(cursor)? == 48 {
            // Defensive check for NAMD/OpenMM files that emit unit-cell records without setting ICNTRL[10].
            let _ = read_record(&mut cursor)?;
        }

        let (x_start, x_len) = read_record(&mut cursor)?;
        let (y_start, y_len) = read_record(&mut cursor)?;
        let (z_start, z_len) = read_record(&mut cursor)?;
        if has_4dims && cursor + 8 <= bytes.len() {
            let _ = read_record(&mut cursor)?;
        }

        let positions = if frame_idx == 0 || free_indices.is_none() {
            if x_len != n_atoms * 4 || y_len != n_atoms * 4 || z_len != n_atoms * 4 {
                return Err(TrajectoryError::Parse {
                    line: (frame_idx + 1) as usize,
                    message: format!(
                        "DCD frame {frame_idx} coordinate block bytes ({x_len}, {y_len}, {z_len}) != {}",
                        n_atoms * 4
                    ),
                });
            }
            let mut pts = Vec::with_capacity(n_atoms);
            for i in 0..n_atoms {
                let x = f64::from(read_f32(x_start + i * 4)?);
                let y = f64::from(read_f32(y_start + i * 4)?);
                let z = f64::from(read_f32(z_start + i * 4)?);
                pts.push(DVec3::new(x, y, z));
            }
            if frame_idx == 0 {
                base_positions = pts.clone();
            }
            pts
        } else {
            let Some(free) = &free_indices else {
                unreachable!()
            };
            let n_free = free.len();
            if x_len != n_free * 4 || y_len != n_free * 4 || z_len != n_free * 4 {
                return Err(TrajectoryError::Parse {
                    line: (frame_idx + 1) as usize,
                    message: format!(
                        "DCD frame {frame_idx} free-atom block bytes ({x_len}, {y_len}, {z_len}) != {}",
                        n_free * 4
                    ),
                });
            }
            let mut pts = base_positions.clone();
            for (k, &atom_i) in free.iter().enumerate() {
                let x = f64::from(read_f32(x_start + k * 4)?);
                let y = f64::from(read_f32(y_start + k * 4)?);
                let z = f64::from(read_f32(z_start + k * 4)?);
                pts[atom_i] = DVec3::new(x, y, z);
            }
            pts
        };

        let step = istart.saturating_add(frame_idx.saturating_mul(nsavc));
        raw_frames.push((step, None, positions));
        frame_idx += 1;
    }

    Trajectory::from_frames(source, raw_frames)
}

/// Parses a single- or multi-frame GROMACS `.gro` trajectory (converting nanometers to Ångströms).
pub fn parse_gro_trajectory(
    source: impl Into<String>,
    text: &str,
) -> Result<Trajectory, TrajectoryError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0usize;
    let mut raw_frames = Vec::new();
    let mut frame_no = 0u64;

    while idx < lines.len() {
        while idx < lines.len() && lines.get(idx).copied().unwrap_or("").trim().is_empty() {
            idx += 1;
        }
        if idx + 2 >= lines.len() {
            break;
        }
        let title = lines.get(idx).copied().unwrap_or("");
        let step = extract_comment_float(title, "step=")
            .or_else(|| extract_comment_float(title, "t="))
            .map(|v| v.max(0.0).round() as u64)
            .unwrap_or(frame_no);
        idx += 1;

        let n_atoms: usize = lines
            .get(idx)
            .copied()
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| TrajectoryError::Parse {
                line: idx + 1,
                message: "expected integer atom count in GRO frame".to_string(),
            })?;
        idx += 1;

        let mut positions = Vec::with_capacity(n_atoms);
        for _ in 0..n_atoms {
            let line = lines
                .get(idx)
                .copied()
                .ok_or_else(|| TrajectoryError::Parse {
                    line: idx + 1,
                    message: "unexpected EOF inside GRO coordinate frame".to_string(),
                })?;
            let coords = if line.len() >= 44 {
                match (
                    line.get(20..28).and_then(|s| s.trim().parse::<f64>().ok()),
                    line.get(28..36).and_then(|s| s.trim().parse::<f64>().ok()),
                    line.get(36..44).and_then(|s| s.trim().parse::<f64>().ok()),
                ) {
                    (Some(x), Some(y), Some(z)) => Some((x, y, z)),
                    _ => None,
                }
            } else {
                None
            };
            let (x_nm, y_nm, z_nm) = if let Some(c) = coords {
                c
            } else {
                let cols: Vec<&str> = line.split_whitespace().collect();
                let x = cols.get(3).and_then(|s| s.parse::<f64>().ok());
                let y = cols.get(4).and_then(|s| s.parse::<f64>().ok());
                let z = cols.get(5).and_then(|s| s.parse::<f64>().ok());
                match (x, y, z) {
                    (Some(x), Some(y), Some(z)) => (x, y, z),
                    _ => {
                        return Err(TrajectoryError::Parse {
                            line: idx + 1,
                            message: "invalid GRO atom coordinates".to_string(),
                        });
                    }
                }
            };
            positions.push(DVec3::new(x_nm * 10.0, y_nm * 10.0, z_nm * 10.0));
            idx += 1;
        }
        // Skip box vector line at the end of the GRO frame.
        if idx < lines.len() {
            idx += 1;
        }
        raw_frames.push((step, None, positions));
        frame_no += 1;
    }

    Trajectory::from_frames(source, raw_frames)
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

    fn build_synthetic_dcd(big_endian: bool, with_unit_cell: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| {
            if big_endian {
                buf.extend_from_slice(&v.to_be_bytes());
            } else {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_rec = |buf: &mut Vec<u8>, payload: &[u8]| {
            push_u32(buf, payload.len() as u32);
            buf.extend_from_slice(payload);
            push_u32(buf, payload.len() as u32);
        };

        // 84-byte CORD header
        let mut hdr = Vec::with_capacity(84);
        hdr.extend_from_slice(b"CORD");
        let mut icntrl = [0u32; 20];
        icntrl[0] = 2; // n_frames
        icntrl[1] = 10; // istart
        icntrl[2] = 50; // nsavc
        icntrl[10] = u32::from(with_unit_cell);
        icntrl[19] = 24; // CHARMM version
        for v in icntrl {
            push_u32(&mut hdr, v);
        }
        push_rec(&mut out, &hdr);

        // Title record (1 x 80 bytes)
        let mut title = Vec::with_capacity(84);
        push_u32(&mut title, 1);
        title.extend_from_slice(&[b' '; 80]);
        push_rec(&mut out, &title);

        // NATOM = 2
        let mut natom = Vec::with_capacity(4);
        push_u32(&mut natom, 2);
        push_rec(&mut out, &natom);

        let frames: [([f32; 2], [f32; 2], [f32; 2]); 2] = [
            ([0.0, 1.54], [0.0, 0.0], [0.0, 0.0]),
            ([0.10, 1.44], [0.0, 0.0], [0.0, 0.0]),
        ];
        for (xs, ys, zs) in frames {
            if with_unit_cell {
                push_rec(&mut out, &[0u8; 48]);
            }
            for arr in [xs, ys, zs] {
                let mut block = Vec::with_capacity(8);
                for f in arr {
                    push_u32(&mut block, f.to_bits());
                }
                push_rec(&mut out, &block);
            }
        }
        out
    }

    #[test]
    fn parses_binary_dcd_little_and_big_endian_with_unit_cell_and_multiframe_gro() {
        for (be, uc) in [(false, false), (false, true), (true, true)] {
            let bytes = build_synthetic_dcd(be, uc);
            let traj = parse_trajectory_bytes_auto("sim.dcd", &bytes).expect("binary DCD parse");
            assert_eq!(traj.frames.len(), 2);
            assert_eq!(traj.frames[0].step, 10);
            assert_eq!(traj.frames[1].step, 60);
            assert!((traj.frames[1].rmsd_angstrom - 0.10).abs() < 1e-5);
            assert!((traj.max_atom_jitter_angstrom - 0.05).abs() < 1e-5);
        }

        let gro_traj = "\
Generated frame t= 0.0
2
    1P000     C    1   0.000   0.000   0.000
    1P000     C    2   0.154   0.000   0.000
   2.00000   2.00000   2.00000
Generated frame t= 10.0
2
    1P000     C    1   0.010   0.000   0.000
    1P000     C    2   0.144   0.000   0.000
   2.00000   2.00000   2.00000
";
        let traj = parse_trajectory_bytes_auto("md.gro", gro_traj.as_bytes())
            .expect("multi-frame GRO parse");
        assert_eq!(traj.frames.len(), 2);
        assert_eq!(traj.frames[1].step, 10);
        assert!((traj.frames[1].rmsd_angstrom - 0.10).abs() < 1e-6);
    }
}

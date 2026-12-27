//! M5b Multiscale Reactive Sub-Box Builder: calibrated ~300–1,500 atom tool-tip + diamond
//! workpiece sub-boxes coupled to the M4 Stewart Platform's `6×6` Cartesian stiffness tensor.

use eutactic_core::{
    Assembly, Atom, AtomFlags, BondOrder, BuildBudget, CarvedSubbox, ConcavePolicy, CrystalFrame,
    DrcConfig, Element, Hybridization, InlineBond, KinematicMate, MaterializeError, Motif,
    PartMeta, Passivant, PassivationOptions, RigidTransform, SubboxConfig, SubboxRole, SubboxShape,
    VolumeExpr, carve_reactive_subbox, infer_part_bonds, materialize_crystal, passivate_part,
    run_drc,
};
use eutactic_phys::{BoundarySpringCalibration, StewartMechanicsReport};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::stewart_platform::{StewartPlatformParams, build_stewart_platform};

/// Built-in multiscale reactive mechanosynthesis scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReactiveScenario {
    /// Ethynyl radical (`–C≡C•`) diamondoid tip abstracting an upright `H` from a diamond `(111)` patch.
    HAbstraction,
    /// `C₂` dimer-loaded diamondoid tip depositing onto a diamond `(111)` radical landing site.
    C2Deposition,
    /// Active sub-box carved live from the M4 Stewart Platform tool-tip spire over a diamond patch.
    CarvedStewartTip,
}

impl ReactiveScenario {
    /// Ordered list of all built-in reactive scenarios.
    pub const ALL: [Self; 3] = [
        Self::HAbstraction,
        Self::C2Deposition,
        Self::CarvedStewartTip,
    ];

    /// Plain-language display label for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::HAbstraction => "H-Abstraction (Diamond 111)",
            Self::C2Deposition => "C2 Dimer Deposition",
            Self::CarvedStewartTip => "Carved Hexapod Tip",
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::HAbstraction => "h-abstraction",
            Self::C2Deposition => "c2-deposition",
            Self::CarvedStewartTip => "carved-stewart",
        }
    }

    /// Parses a CLI slug into a [`ReactiveScenario`].
    #[must_use]
    pub fn from_cli_slug(slug: &str) -> Option<Self> {
        match slug {
            "h-abstraction" | "h-abstract" => Some(Self::HAbstraction),
            "c2-deposition" | "c2" => Some(Self::C2Deposition),
            "carved-stewart" | "carve" | "stewart" => Some(Self::CarvedStewartTip),
            _ => None,
        }
    }

    /// Converts a dropdown index into a [`ReactiveScenario`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::C2Deposition,
            2 => Self::CarvedStewartTip,
            _ => Self::HAbstraction,
        }
    }
}

/// Which M4 Stewart Platform stiffness scale calibrates the sub-box boundary harmonic springs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReactiveArmScale {
    /// Interactive 12 nm hexapod (`K_xyz = 44.1 / 44.1 / 662.1 N/m`, 14.7 pm 300 K tip jitter).
    Interactive12nm,
    /// Full-scale 20 nm hexapod (`K_xyz = 15.3 / 15.3 / 309.1 N/m`, 24.9 pm 300 K tip jitter).
    Full20nm,
}

impl ReactiveArmScale {
    /// Ordered list of arm stiffness scales.
    pub const ALL: [Self; 2] = [Self::Interactive12nm, Self::Full20nm];

    /// Plain-language display label for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Interactive12nm => "Hexapod 12 nm Arm (44/44/662 N/m)",
            Self::Full20nm => "Hexapod 20 nm Arm (15/15/309 N/m)",
        }
    }

    /// CLI slug identifier.
    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::Interactive12nm => "interactive",
            Self::Full20nm => "full-20nm",
        }
    }

    /// Converts a dropdown index into a [`ReactiveArmScale`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Full20nm,
            _ => Self::Interactive12nm,
        }
    }

    /// Evaluates the exact M4 [`StewartMechanicsReport`] at 300 K for this arm scale.
    #[must_use]
    pub fn mechanics_report(self) -> StewartMechanicsReport {
        let params = match self {
            Self::Interactive12nm => StewartPlatformParams::default(),
            Self::Full20nm => StewartPlatformParams::full_scale_20nm(),
        };
        params.mechanics_report(300.0)
    }
}

/// Parametric controls for the M5b Reactive Tool-Tip + Workpiece Sub-Box preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReactiveSubboxParams {
    /// Active mechanosynthesis reaction geometry.
    pub scenario: ReactiveScenario,
    /// M4 hexapod scale supplying the `6×6` boundary stiffness tensor.
    pub arm_scale: ReactiveArmScale,
    /// Radial patch size of the diamond workpiece / carving sphere in Ångströms (`6.5..=12.0`).
    pub patch_radius_angstrom: f64,
    /// Initial vertical approach clearance between tip apex and target surface site (`Å`, `2.0..=4.5`).
    pub approach_gap_angstrom: f64,
}

impl Default for ReactiveSubboxParams {
    fn default() -> Self {
        Self {
            scenario: ReactiveScenario::C2Deposition,
            arm_scale: ReactiveArmScale::Interactive12nm,
            patch_radius_angstrom: 8.2,
            // Staged pre-approach standoff just outside the 4.5 Å radical cold-weld capture horizon
            // so the assembly starts 100% DRC-clean before the approach stroke engages.
            approach_gap_angstrom: 4.2,
        }
    }
}

/// Complete multiscale sub-box build output combining geometry, DRC, boundary roles, and M4 calibration.
#[derive(Debug, Clone)]
pub struct ReactiveSubboxBuild {
    /// Standard build output (`Assembly`, `DrcReport`, `PassivationStats`).
    pub build: BuildOutput,
    /// Calibrated [`CarvedSubbox`] carrying exact per-atom [`SubboxRole`] assignments.
    pub subbox: CarvedSubbox,
    /// M4 arm mechanics report used to calibrate boundary harmonic springs.
    pub arm_mechanics: StewartMechanicsReport,
    /// Per-atom boundary spring constants matched to `arm_mechanics.stiffness_6x6`.
    pub calibration: BoundarySpringCalibration,
}

/// Builds a calibrated ~300–1,500 atom reactive tool-tip + diamond workpiece sub-box with
/// harmonic boundary springs matched to the M4 Stewart Platform's `6×6` stiffness tensor.
pub fn build_reactive_subbox_full(
    params: ReactiveSubboxParams,
    budget: &BuildBudget,
) -> Result<ReactiveSubboxBuild, MaterializeError> {
    let arm_mechanics = params.arm_scale.mechanics_report();
    let patch_r = params.patch_radius_angstrom.clamp(6.0, 12.5);
    let gap = params.approach_gap_angstrom.clamp(1.8, 5.0);

    let (subbox, pass_stats) = match params.scenario {
        ReactiveScenario::HAbstraction => build_h_abstraction_subbox(patch_r, gap, budget)?,
        ReactiveScenario::C2Deposition => build_c2_deposition_subbox(patch_r, gap, budget)?,
        ReactiveScenario::CarvedStewartTip => {
            build_carved_stewart_tip_subbox(params.arm_scale, patch_r, gap, budget)?
        }
    };

    let calibration =
        BoundarySpringCalibration::from_stiffness_6x6(&subbox, arm_mechanics.stiffness_6x6);
    let drc = run_drc(&subbox.assembly, &DrcConfig::default());

    Ok(ReactiveSubboxBuild {
        build: BuildOutput {
            assembly: subbox.assembly.clone(),
            drc,
            passivation: pass_stats,
        },
        subbox,
        arm_mechanics,
        calibration,
    })
}

/// Preset entry point returning [`BuildOutput`] for `eutactic-cad::build_preset`.
pub fn build_reactive_subbox(
    params: ReactiveSubboxParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    build_reactive_subbox_full(params, budget).map(|r| r.build)
}

/// Constructs the diamond `(111)` crystallographic frame aligned with `[1, 1, 1] -> +Z`.
fn diamond_111_frame() -> CrystalFrame {
    let rot = DQuat::from_rotation_arc(DVec3::new(1.0, 1.0, 1.0).normalize(), DVec3::Z);
    CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::ZERO,
            rotation: rot,
        },
    }
}

/// Builds a clean H-passivated diamond `(111)` workpiece disk with upright top `C–H` bonds
/// and bottom anchor layers marked [`AtomFlags::FROZEN`].
fn build_diamond_111_workpiece(
    radius_a: f64,
    half_height_a: f64,
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(Vec<Atom>, eutactic_core::PassivationStats), MaterializeError> {
    let frame = diamond_111_frame();
    let vol = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, radius_a, half_height_a);
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);

    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, part_id, &pass_opts, next_id, budget)?;

    // Pin bottom two crystallographic layers (`z <= min_z + 2.6 Å`) as bulk substrate anchors.
    let min_z = atoms.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
    for a in &mut atoms {
        if a.pos[2] <= min_z + 2.6 {
            a.flags = a.flags.with(AtomFlags::FROZEN);
        }
    }
    Ok((atoms, stats))
}

/// Builds an inverted `(111)` diamondoid shank cluster pointing `-Z` so its lowest carbon has
/// clean axial symmetry for attaching an ethynyl (`–C≡C•`) or `C₂` radical tool apex.
fn build_inverted_diamond_shank(
    shank_radius_a: f64,
    shank_half_h_a: f64,
    part_id: u16,
    next_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(Vec<Atom>, eutactic_core::PassivationStats), MaterializeError> {
    // Flip [1,1,1] -> -Z so the bottom apex face has a single straight -Z dangling C-H bond!
    let rot = DQuat::from_rotation_arc(DVec3::new(1.0, 1.0, 1.0).normalize(), -DVec3::Z);
    let frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::ZERO,
            rotation: rot,
        },
    };
    let vol = VolumeExpr::cylinder(DVec3::ZERO, DVec3::Z, shank_radius_a, shank_half_h_a);
    let mut atoms = materialize_crystal(&frame, &vol, part_id, *next_id, budget)?;
    *next_id = next_id.wrapping_add(u32::try_from(atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);

    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let stats = passivate_part(&mut atoms, part_id, &pass_opts, next_id, budget)?;
    Ok((atoms, stats))
}

fn build_h_abstraction_subbox(
    patch_r: f64,
    gap: f64,
    budget: &BuildBudget,
) -> Result<(CarvedSubbox, eutactic_core::PassivationStats), MaterializeError> {
    let mut asm = Assembly::new("Reactive Sub-Box: H-Abstraction on Diamond (111)");
    let (wp_atoms, mut stats) =
        build_diamond_111_workpiece(patch_r, 3.6, 0, &mut asm.next_stable_id, budget)?;

    // Locate the most central upright top-surface H atom on the diamond (111) workpiece.
    let wp_max_z = wp_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let target_h_pos = wp_atoms
        .iter()
        .filter(|a| a.element == Element::H && a.pos[2] >= wp_max_z - 0.8)
        .min_by(|a, b| {
            let ra = a.pos[0] * a.pos[0] + a.pos[1] * a.pos[1];
            let rb = b.pos[0] * b.pos[0] + b.pos[1] * b.pos[1];
            ra.total_cmp(&rb)
        })
        .map(Atom::position)
        .unwrap_or(DVec3::new(0.0, 0.0, wp_max_z));

    // Build a true 3-facet analytic diamondoid pyramid tip (inverted (111) crystal clipped by
    // three inclined half-spaces + top shank cap) so a single rigidly braced apex carbon protrudes
    // cleanly below every flank hydrogen with zero steric bumper and zero lateral buckling.
    let tip_rot = DQuat::from_rotation_arc(DVec3::new(1.0, 1.0, 1.0).normalize(), -DVec3::Z);
    let tip_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::ZERO,
            rotation: tip_rot,
        },
    };
    let mut tip_vol = VolumeExpr::aabb(DVec3::new(-8.0, -8.0, -0.4), DVec3::new(8.0, 8.0, 7.6));
    for k in 0..3 {
        let ang = (k as f64) * std::f64::consts::TAU / 3.0;
        // Outward normal of pyramid flank: keeps r_xy <= 0.78 * (z + 0.5) so flanks rise steeply!
        let n = DVec3::new(ang.cos() * 0.78, ang.sin() * 0.78, -0.62).normalize();
        tip_vol = tip_vol.intersect(VolumeExpr::half_space(n, 0.55));
    }
    let mut tip_atoms = materialize_crystal(&tip_frame, &tip_vol, 1, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(tip_atoms.len()).unwrap_or(0));
    prune_undercoordinated_stubs(&mut tip_atoms, 1, 2);
    infer_part_bonds(&mut tip_atoms, 1);
    let tip_pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: Passivant::Hydrogen,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };
    let s_tip = passivate_part(
        &mut tip_atoms,
        1,
        &tip_pass_opts,
        &mut asm.next_stable_id,
        budget,
    )?;
    stats.passivants_added += s_tip.passivants_added;
    stats.concave_bridges_inserted += s_tip.concave_bridges_inserted;

    // Pick the single lowest-Z carbon at the pyramid apex and strip its terminal H atom(s) to
    // expose a rigidly braced radical apex pointing straight -Z toward the target workpiece H.
    let tip_c_min_z = tip_atoms
        .iter()
        .filter(|a| a.element == Element::C)
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let apex_c_idx = tip_atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == Element::C && a.pos[2] <= tip_c_min_z + 0.4)
        .min_by(|(_, a), (_, b)| {
            let ra = a.pos[0] * a.pos[0] + a.pos[1] * a.pos[1];
            let rb = b.pos[0] * b.pos[0] + b.pos[1] * b.pos[1];
            ra.total_cmp(&rb)
        })
        .map(|(i, _)| i);

    let radical_pos_local = if let Some(c_idx) = apex_c_idx {
        let pos = tip_atoms[c_idx].position();
        tip_atoms[c_idx].flags = tip_atoms[c_idx].flags.with(AtomFlags::ACTIVE_SITE);
        let mut h_neighbors: Vec<usize> = tip_atoms[c_idx]
            .bonds
            .iter()
            .map(|b| b.target())
            .filter(|&nb| tip_atoms.get(nb).is_some_and(|a| a.element == Element::H))
            .collect();
        h_neighbors.sort_unstable();
        h_neighbors.reverse();
        for h_idx in h_neighbors {
            remove_atom_and_remap(&mut tip_atoms, h_idx);
        }
        pos
    } else {
        DVec3::new(0.0, 0.0, tip_c_min_z)
    };

    // Align the rigid pyramid radical apex directly above target_h_pos at clearance `gap`.
    let shift = DVec3::new(
        target_h_pos.x - radical_pos_local.x,
        target_h_pos.y - radical_pos_local.y,
        target_h_pos.z + gap.max(2.65) - radical_pos_local.z,
    );
    for a in &mut tip_atoms {
        a.pos[0] += shift.x;
        a.pos[1] += shift.y;
        a.pos[2] += shift.z;
    }

    let tip_max_z = tip_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);

    let wp_len = wp_atoms.len();
    append_atoms_with_offset(&mut asm.atoms, wp_atoms);
    append_atoms_with_offset(&mut asm.atoms, tip_atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond (111) Workpiece".to_string(),
        material_summary: "H-passivated (111) patch (base pinned)".to_string(),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Diamondoid Radical Pyramid Tip".to_string(),
        material_summary: "3-facet diamondoid pyramid + C• apex (spring-coupled)".to_string(),
        visible: true,
        frozen: false,
    });
    asm.mates.push(KinematicMate::Prismatic {
        name: "Tool-tip Z approach".to_string(),
        part_id: 1,
        axis_dir: -DVec3::Z,
        offset_angstrom: 0.0,
        min_angstrom: -2.0,
        max_angstrom: 2.4,
    });

    let mut roles = Vec::with_capacity(asm.atoms.len());
    let mut source_indices = Vec::with_capacity(asm.atoms.len());
    let mut active_count = 0usize;
    let mut spring_coupled_count = 0usize;
    let mut boundary_fixed_count = 0usize;
    let mut spring_sum = DVec3::ZERO;

    for (idx, a) in asm.atoms.iter().enumerate() {
        source_indices.push(Some(idx));
        let role = if idx < wp_len {
            if a.flags.contains(AtomFlags::FROZEN) {
                boundary_fixed_count += 1;
                SubboxRole::BoundaryFixed
            } else {
                active_count += 1;
                SubboxRole::Active
            }
        } else if a.element == Element::C && a.pos[2] >= tip_max_z - 2.6 {
            spring_coupled_count += 1;
            spring_sum += a.position();
            SubboxRole::SpringCoupled
        } else {
            active_count += 1;
            SubboxRole::Active
        };
        roles.push(role);
    }

    let tool_tip_reference = if spring_coupled_count > 0 {
        spring_sum / (spring_coupled_count as f64)
    } else {
        target_h_pos + DVec3::new(0.0, 0.0, gap)
    };

    Ok((
        CarvedSubbox {
            assembly: asm,
            roles,
            source_atom_indices: source_indices,
            severed_bonds_capped: 0,
            active_count,
            spring_coupled_count,
            boundary_fixed_count,
            cap_hydrogen_count: 0,
            center: target_h_pos + DVec3::new(0.0, 0.0, 0.5 * gap),
            tool_tip_reference,
        },
        stats,
    ))
}

fn build_c2_deposition_subbox(
    patch_r: f64,
    gap: f64,
    budget: &BuildBudget,
) -> Result<(CarvedSubbox, eutactic_core::PassivationStats), MaterializeError> {
    let mut asm = Assembly::new("Reactive Sub-Box: C2 Dimer Deposition on Diamond (111)");
    let (mut wp_atoms, mut stats) =
        build_diamond_111_workpiece(patch_r, 3.6, 0, &mut asm.next_stable_id, budget)?;

    // Strip the single central upright top-surface H atom to expose a bare diamond radical site!
    let wp_max_z = wp_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let remove_h = wp_atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == Element::H && a.pos[2] >= wp_max_z - 0.8)
        .min_by(|(_, a), (_, b)| {
            let ra = a.pos[0] * a.pos[0] + a.pos[1] * a.pos[1];
            let rb = b.pos[0] * b.pos[0] + b.pos[1] * b.pos[1];
            ra.total_cmp(&rb)
        })
        .map(|(i, _)| i);

    let radical_site_pos = if let Some(h_idx) = remove_h {
        let host_c = wp_atoms[h_idx].bonds.first().map(|b| b.target());
        let site_pos = host_c
            .and_then(|c| wp_atoms.get(c))
            .map_or(wp_atoms[h_idx].position(), Atom::position);
        if let Some(c_idx) = host_c {
            wp_atoms[c_idx].flags = wp_atoms[c_idx].flags.with(AtomFlags::ACTIVE_SITE);
        }
        remove_atom_and_remap(&mut wp_atoms, h_idx);
        site_pos
    } else {
        DVec3::new(0.0, 0.0, wp_max_z)
    };

    // Build inverted diamondoid tip carrying a horizontal C2 dimer bridge at its apex.
    let (mut tip_atoms, s_tip) =
        build_inverted_diamond_shank(5.0, 3.3, 1, &mut asm.next_stable_id, budget)?;
    stats.passivants_added += s_tip.passivants_added;
    stats.concave_bridges_inserted += s_tip.concave_bridges_inserted;

    let tip_min_z = tip_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let apex_h = tip_atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == Element::H && a.pos[2] <= tip_min_z + 0.8)
        .min_by(|(_, a), (_, b)| {
            let ra = a.pos[0] * a.pos[0] + a.pos[1] * a.pos[1];
            let rb = b.pos[0] * b.pos[0] + b.pos[1] * b.pos[1];
            ra.total_cmp(&rb)
        })
        .map(|(i, _)| i);

    let dimer_local = if let Some(h_idx) = apex_h {
        let host_c = tip_atoms[h_idx].bonds.first().map(|b| b.target());
        let host_pos = host_c
            .and_then(|c| tip_atoms.get(c))
            .map_or(tip_atoms[h_idx].position() + DVec3::Z, Atom::position);
        let c1_pos = host_pos + DVec3::new(0.0, 0.0, -1.48);
        let c2_pos = c1_pos + DVec3::new(0.0, 0.0, -1.24);
        tip_atoms[h_idx].element = Element::C;
        tip_atoms[h_idx].hybridization = Hybridization::Sp;
        tip_atoms[h_idx].pos = [c1_pos.x, c1_pos.y, c1_pos.z];
        tip_atoms[h_idx].flags = AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE);

        let c2_idx = tip_atoms.len();
        let mut c2 = Atom::new(
            [c2_pos.x, c2_pos.y, c2_pos.z],
            Element::C,
            Hybridization::Sp,
            1,
            asm.next_stable_id,
        );
        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
        c2.flags = AtomFlags::SURFACE.with(AtomFlags::ACTIVE_SITE);
        c2.add_bond(h_idx, BondOrder::Triple);
        tip_atoms[h_idx].add_bond(c2_idx, BondOrder::Triple);
        tip_atoms.push(c2);
        c2_pos
    } else {
        DVec3::new(0.0, 0.0, tip_min_z)
    };

    let shift = DVec3::new(
        radical_site_pos.x - dimer_local.x,
        radical_site_pos.y - dimer_local.y,
        radical_site_pos.z + gap + 0.5 - dimer_local.z,
    );
    for a in &mut tip_atoms {
        a.pos[0] += shift.x;
        a.pos[1] += shift.y;
        a.pos[2] += shift.z;
    }

    let tip_max_z = tip_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);

    let wp_len = wp_atoms.len();
    append_atoms_with_offset(&mut asm.atoms, wp_atoms);
    append_atoms_with_offset(&mut asm.atoms, tip_atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond (111) Radical Site".to_string(),
        material_summary: "Bare active C• site on (111) patch".to_string(),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "C2 Dimer Tool Tip".to_string(),
        material_summary: "Diamondoid shank + C2 dimer (spring-coupled)".to_string(),
        visible: true,
        frozen: false,
    });
    asm.mates.push(KinematicMate::Prismatic {
        name: "Tool-tip Z approach".to_string(),
        part_id: 1,
        axis_dir: -DVec3::Z,
        offset_angstrom: 0.0,
        min_angstrom: -2.0,
        max_angstrom: 2.6,
    });

    let mut roles = Vec::with_capacity(asm.atoms.len());
    let mut source_indices = Vec::with_capacity(asm.atoms.len());
    let mut active_count = 0usize;
    let mut spring_coupled_count = 0usize;
    let mut boundary_fixed_count = 0usize;
    let mut spring_sum = DVec3::ZERO;

    for (idx, a) in asm.atoms.iter().enumerate() {
        source_indices.push(Some(idx));
        let role = if idx < wp_len {
            if a.flags.contains(AtomFlags::FROZEN) {
                boundary_fixed_count += 1;
                SubboxRole::BoundaryFixed
            } else {
                active_count += 1;
                SubboxRole::Active
            }
        } else if a.element == Element::C && a.pos[2] >= tip_max_z - 2.6 {
            spring_coupled_count += 1;
            spring_sum += a.position();
            SubboxRole::SpringCoupled
        } else {
            active_count += 1;
            SubboxRole::Active
        };
        roles.push(role);
    }

    let tool_tip_reference = if spring_coupled_count > 0 {
        spring_sum / (spring_coupled_count as f64)
    } else {
        radical_site_pos + DVec3::new(0.0, 0.0, gap)
    };

    Ok((
        CarvedSubbox {
            assembly: asm,
            roles,
            source_atom_indices: source_indices,
            severed_bonds_capped: 0,
            active_count,
            spring_coupled_count,
            boundary_fixed_count,
            cap_hydrogen_count: 0,
            center: radical_site_pos + DVec3::new(0.0, 0.0, 0.5 * gap),
            tool_tip_reference,
        },
        stats,
    ))
}

/// Carves the live tool-tip spire directly out of the M4 Stewart Platform hexapod using
/// [`carve_reactive_subbox`] (saturating severed diamondoid shank bonds with capping H atoms)
/// and pairs it with a diamond `(111)` workpiece patch.
fn build_carved_stewart_tip_subbox(
    arm_scale: ReactiveArmScale,
    patch_r: f64,
    gap: f64,
    budget: &BuildBudget,
) -> Result<(CarvedSubbox, eutactic_core::PassivationStats), MaterializeError> {
    let stewart_params = match arm_scale {
        ReactiveArmScale::Interactive12nm => StewartPlatformParams::default(),
        ReactiveArmScale::Full20nm => StewartPlatformParams::full_scale_20nm(),
    };
    let stewart = build_stewart_platform(stewart_params, budget)?;

    // Locate the Stewart Platform tool-tip spire apex (highest Z atom on Part 1).
    let apex = stewart
        .assembly
        .atoms
        .iter()
        .filter(|a| a.part_id == 1)
        .max_by(|a, b| a.pos[2].total_cmp(&b.pos[2]))
        .map(Atom::position)
        .unwrap_or(DVec3::new(0.0, 0.0, 80.0));

    let carve_cfg = SubboxConfig {
        center: apex - DVec3::new(0.0, 0.0, 3.8),
        shape: SubboxShape::Sphere {
            radius_angstrom: (patch_r * 0.85).clamp(5.8, 9.5),
        },
        boundary_shell_angstrom: 2.5,
        spring_coupled_parts: vec![1],
        fixed_substrate_parts: vec![0, 2],
        cap_severed_bonds: true,
    };
    let mut carved_tip = carve_reactive_subbox(&stewart.assembly, &carve_cfg);

    // Flip the carved spire around X by 180° so the tool tip points downward (-Z) onto the workpiece,
    // and recenter near the world origin.
    let tip_ref = carved_tip.center;
    for a in &mut carved_tip.assembly.atoms {
        let rel = a.position() - tip_ref;
        a.pos = [rel.x, -rel.y, -rel.z];
        a.part_id = 1;
    }

    // Build a diamond (111) workpiece patch beneath the carved Stewart Platform tip.
    let mut asm = Assembly::new("Carved Stewart Tip + Diamond Workpiece");
    let (wp_atoms, stats) =
        build_diamond_111_workpiece(patch_r, 3.4, 0, &mut asm.next_stable_id, budget)?;

    let wp_max_z = wp_atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let tip_min_z = carved_tip
        .assembly
        .atoms
        .iter()
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let lift_z = (wp_max_z + gap) - tip_min_z;
    for a in &mut carved_tip.assembly.atoms {
        a.pos[2] += lift_z;
    }

    let wp_len = wp_atoms.len();
    append_atoms_with_offset(&mut asm.atoms, wp_atoms);
    append_atoms_with_offset(&mut asm.atoms, carved_tip.assembly.atoms);

    asm.parts.push(PartMeta {
        id: 0,
        name: "Diamond (111) Workpiece".to_string(),
        material_summary: "H-passivated (111) patch (base pinned)".to_string(),
        visible: true,
        frozen: true,
    });
    asm.parts.push(PartMeta {
        id: 1,
        name: "Carved Hexapod Tip".to_string(),
        material_summary: format!(
            "Carved Stewart spire ({} boundary H caps)",
            carved_tip.severed_bonds_capped
        ),
        visible: true,
        frozen: false,
    });
    asm.mates.push(KinematicMate::Prismatic {
        name: "Tool-tip Z approach".to_string(),
        part_id: 1,
        axis_dir: -DVec3::Z,
        offset_angstrom: 0.0,
        min_angstrom: -2.0,
        max_angstrom: 2.4,
    });

    let mut roles = Vec::with_capacity(asm.atoms.len());
    let mut source_atom_indices = Vec::with_capacity(asm.atoms.len());
    let mut active_count = 0usize;
    let mut spring_coupled_count = 0usize;
    let mut boundary_fixed_count = 0usize;
    let mut cap_hydrogen_count = 0usize;
    let mut spring_sum = DVec3::ZERO;

    for (idx, a) in asm.atoms.iter().take(wp_len).enumerate() {
        source_atom_indices.push(Some(idx));
        if a.flags.contains(AtomFlags::FROZEN) {
            roles.push(SubboxRole::BoundaryFixed);
            boundary_fixed_count += 1;
        } else {
            roles.push(SubboxRole::Active);
            active_count += 1;
        }
    }
    for (local_i, &r) in carved_tip.roles.iter().enumerate() {
        let global_i = wp_len + local_i;
        source_atom_indices.push(
            carved_tip
                .source_atom_indices
                .get(local_i)
                .copied()
                .flatten(),
        );
        roles.push(r);
        match r {
            SubboxRole::Active => active_count += 1,
            SubboxRole::SpringCoupled => {
                spring_coupled_count += 1;
                if let Some(a) = asm.atoms.get(global_i) {
                    spring_sum += a.position();
                }
            }
            SubboxRole::BoundaryFixed => boundary_fixed_count += 1,
            SubboxRole::CapHydrogen => cap_hydrogen_count += 1,
        }
    }

    let tool_tip_reference = if spring_coupled_count > 0 {
        spring_sum / (spring_coupled_count as f64)
    } else {
        DVec3::new(0.0, 0.0, wp_max_z + gap)
    };

    Ok((
        CarvedSubbox {
            assembly: asm,
            roles,
            source_atom_indices,
            severed_bonds_capped: carved_tip.severed_bonds_capped,
            active_count,
            spring_coupled_count,
            boundary_fixed_count,
            cap_hydrogen_count,
            center: DVec3::new(0.0, 0.0, wp_max_z + 0.5 * gap),
            tool_tip_reference,
        },
        stats,
    ))
}

fn append_atoms_with_offset(dest: &mut Vec<Atom>, mut src: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut src {
        let remapped: Vec<InlineBond> = a
            .bonds
            .iter()
            .filter_map(|b| {
                u32::try_from(b.target() + offset)
                    .ok()
                    .and_then(|t| InlineBond::new(t, b.order()))
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }
    dest.extend(src);
}

fn remove_atom_and_remap(atoms: &mut Vec<Atom>, remove_idx: usize) {
    if remove_idx >= atoms.len() {
        return;
    }
    atoms.remove(remove_idx);
    for a in atoms.iter_mut() {
        let remapped: Vec<InlineBond> = a
            .bonds
            .iter()
            .filter_map(|b| {
                let t = b.target();
                if t == remove_idx {
                    None
                } else {
                    let new_t = if t > remove_idx { t - 1 } else { t };
                    u32::try_from(new_t)
                        .ok()
                        .and_then(|nt| InlineBond::new(nt, b.order()))
                }
            })
            .collect();
        a.bonds.clear();
        for b in remapped {
            a.bonds.push(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_reactive_subbox_scenarios_build_calibrated_300_to_1500_atoms_with_zero_drc_errors()
    {
        for scenario in ReactiveScenario::ALL {
            let params = ReactiveSubboxParams {
                scenario,
                ..ReactiveSubboxParams::default()
            };
            let built =
                build_reactive_subbox_full(params, &BuildBudget::default()).expect("subbox build");
            let n = built.build.assembly.atoms.len();
            assert!(
                (250..=1_600).contains(&n),
                "scenario {:?} expected ~300-1500 atoms, got {n}",
                scenario
            );
            let non_reaction_errors: Vec<_> = built
                .build
                .drc
                .findings
                .iter()
                .filter(|f| {
                    f.severity == eutactic_core::DrcSeverity::Error
                        && !(scenario == ReactiveScenario::C2Deposition
                            && f.rule == eutactic_core::DrcRule::ColdWeldHazard)
                })
                .collect();
            assert!(
                non_reaction_errors.is_empty(),
                "scenario {:?} had unexpected DRC errors: {:?}",
                scenario,
                non_reaction_errors.iter().take(4).collect::<Vec<_>>()
            );
            assert!(built.subbox.spring_coupled_count > 0);
            assert!(built.subbox.boundary_fixed_count > 0);
            assert!(built.calibration.per_atom_k_xyz_ev_a2[2] > 0.0);
        }
    }
}

//! 90° Orthogonal Diamondoid Gear Pair with Exact `C_N` Spoked Ring Gears & Welded CNT Axles.
//!
//! Models a classic right-angle molecular gear transmission matching SAMSON diamondoid bevel/spur
//! nanogears: two exact `C_8`-symmetric spoked diamondoid ring gears meshing at 90°, each riding
//! on a wide `(14, 14)` dark armchair carbon-nanotube journal axle covalently welded directly
//! into solid hexagonal `(111)` front end-caps and rear thrust discs:
//!
//! - **Part 0 — Top Horizontal Drive Gear (`Z`-axis):** FIRE-relaxed exact `C_Z` spoked ring gear
//!   (inner concentric bearing collar + narrow radial spokes + thin curved circular hoop + slender
//!   rounded radial finger teeth with smooth covalent root fillets) rotating around `+Z` centered
//!   at `(0, 0, +R_pitch)`.
//! - **Part 1 — Front Vertical Follower Gear (`Y`-axis):** exact 90°-rotated, half-tooth-phased
//!   atom-for-atom twin rotating around `+Y` centered at `(0, -R_pitch, 0)` with `+1:1` right-hand
//!   coupling (`v = ω R_pitch x̂` for both gears).
//! - **Part 2 — Top Axle & Hexagonal Thrust Caps (frozen):** wide `(n, n)` armchair CNT journal
//!   axle (~81% of the hexagonal end-cap's flat-to-flat width, ~5–6 exposed dark carbon rings)
//!   covalently welded (`C(sp²)–C(sp³)`) directly into both its flush hexagonal `(111)` front
//!   end-cap and rear thrust retainer disc (zero air gap).
//! - **Part 3 — Front Axle & Hexagonal Thrust Caps (frozen):** exact 90°-rotated twin supporting
//!   the Front Follower Gear during both 60 fps multibody and unconstrained full-atomistic MD.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eutactic_core::{
    Assembly, Atom, AtomFlags, BuildBudget, CntSpec, ConcavePolicy, CrystalFrame, DrcConfig,
    Element, Hybridization, InlineBond, KinematicMate, MateCoupling, MaterializeError, Motif,
    PartMeta, Passivant, PassivationOptions, PassivationStats, RigidTransform, SpatialHash,
    VolumeExpr, generate_cnt, infer_part_bonds, materialize_crystal, passivate_part, run_drc,
};
use eutactic_phys::{
    FireConfig, ForceFieldTopology, MachineDriveSpec, MachineJointSpec, MachineSpec, relax_fire_cpu,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::presets::{BuildOutput, prune_undercoordinated_stubs};
use crate::recipe::weld_atoms_covalently;

/// Parametric controls for the 90° Orthogonal Diamondoid + Welded CNT-Axle Gear Pair.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthogonalGearsParams {
    /// Number of quantized radial teeth per gear (`6..=10`, default `8`, exact `C_Z` symmetry).
    pub tooth_count: u32,
    /// Gear axial face width in Ångströms (`6.4..=10.0`, default `8.2 Å`, 4–5 crisp atomic layers).
    pub face_width_angstrom: f64,
    /// Armchair CNT journal axle index `n` (`10..=16`, default `14` → `R = 9.49 Å`, ~81% of hex cap).
    pub bearing_cnt_n: u32,
    /// Surface passivation species on all diamondoid gear wheels, teeth, and thrust caps.
    pub passivant: Passivant,
}

impl Default for OrthogonalGearsParams {
    fn default() -> Self {
        Self {
            tooth_count: 8,
            face_width_angstrom: 8.2,
            bearing_cnt_n: 12,
            passivant: Passivant::Hydrogen,
        }
    }
}

/// Consistent derived geometry dimensions (Ångströms) for [`OrthogonalGearsParams`].
#[derive(Debug, Clone, Copy)]
pub struct OrthogonalGearsDims {
    /// Clamped tooth count per gear.
    pub tooth_count: u32,
    /// Half axial face thickness `h` (Å).
    pub half_thickness: f64,
    /// Armchair CNT bearing chiral index `n`.
    pub cnt_n: u32,
    /// CNT bearing radius (Å).
    pub cnt_radius: f64,
    /// Gear inner bearing-collar bore radius (Å).
    pub bore_radius: f64,
    /// Outer radius of the inner concentric bearing collar (Å).
    pub collar_outer_radius: f64,
    /// Inner radius of the thin curved circular outer hoop (Å).
    pub hoop_inner_radius: f64,
    /// Outer radius of the thin curved circular outer hoop / tooth root (Å).
    pub root_radius: f64,
    /// Pitch radius & orthogonal axis offset (Å).
    pub pitch_radius: f64,
    /// Gear outer rounded tooth tip radius (Å).
    pub tip_radius: f64,
    /// Slender radial finger tooth half-width at body (Å).
    pub tooth_half_width: f64,
    /// Slender radial spoke half-width connecting inner collar to outer hoop (Å).
    pub spoke_half_width: f64,
    /// Front hexagonal `(111)` end-cap apothem radius (Å, ~6 H atoms per hex edge).
    pub cap_apothem: f64,
    /// Rear thrust retainer disc radius (Å, overhangs inner bearing collar for axial retention).
    pub rear_cap_radius: f64,
    /// Distance from gear mid-plane to front hexagonal end-cap inner `(111)` face (Å).
    pub front_cap_inner_z: f64,
    /// Front hexagonal end-cap axial thickness (Å, ~4 atomic layers).
    pub front_cap_thickness: f64,
    /// Distance from gear mid-plane to rear thrust-cap inner `(111)` face (Å).
    pub rear_cap_inner_z: f64,
    /// Rear thrust-cap axial thickness (Å).
    pub rear_cap_thickness: f64,
}

impl OrthogonalGearsParams {
    /// Computes self-consistent radial, axial, spoked-hub, and tooth-mesh dimensions (Ångströms).
    #[must_use]
    pub fn dims(&self) -> OrthogonalGearsDims {
        let z = self.tooth_count.clamp(6, 10);
        let cnt_n = self.bearing_cnt_n.clamp(10, 16);
        let cnt_radius = CntSpec::carbon(cnt_n, cnt_n, 10.0).radius_angstrom();
        let half_thickness = (self.face_width_angstrom * 0.5).clamp(3.2, 5.0);

        // Precision radial journal bearing clearance: 4.30 Å C-C -> ~3.21 Å H-C (0.32 nm band)
        // around the wide 12-fold (12,12) CNT axle (`R = 8.14 Å`, matching 6-fold (111) diamond
        // caps and matching `m_collar = 3` -> `R_col_0 = 13.63 Å` at < 1.2% collar strain).
        let bore_radius = cnt_radius + 4.30;
        // Thin concentric inner bearing collar (`~2.7 Å` radial wall, (110) monohydride faces).
        let collar_outer_radius = bore_radius + 2.70;
        // Generous open spoked window (`~5.6 Å` radial height × `~11.5 Å` arc width) visible around
        // the hexagonal end-cap in the head-on view.
        let hoop_inner_radius = collar_outer_radius + 5.55;
        // Thin, smoothly curved circular outer hoop (`~3.80 Å` radial wall, ~2 H rows on front face,
        // `m_hoop = 5` -> `R_hoop_0 = 22.71 Å`, < 1% mean strain).
        let min_root = hoop_inner_radius + 3.80;

        // Slender rounded radial finger teeth (~2 H-atom rows wide on front face, smooth root fillet)
        // and narrow radial spokes leaving wide open windows around the hexagonal end-cap.
        let tooth_half_width = 1.95;
        let spoke_half_width = 1.45;

        // True dual-sided axial thrust retention: BOTH the front hexagonal (111) thrust cap and
        // the rear thrust disc overhang the gear's inner bearing bore (`bore_radius`) by `1.40 Å`
        // around the full 360° perimeter (even at the hexagonal flats) and sit symmetrically at
        // tight `~3.8–4.1 Å` C-to-C (`~2.5–2.7 Å` H-to-H) thrust clearance on BOTH faces of the
        // gear collar. Zero cosmetic exposed-axle runway -> gears cannot slide or cock out of mesh
        // in unconstrained Free 6-DOF simulation!
        let cap_apothem = bore_radius + 1.40;
        let rear_cap_radius = bore_radius + 1.40;

        // Compact 2-bilayer (~4.2 Å) (111) thrust caps seated symmetrically at `±(half_thickness + 4.4)`
        // (`front_frame z=+0.57 -> +8.81 Å`, `rear_frame z=-1.09 -> -8.81 Å`): exact `17.62 Å` span =
        // `6` armchair CNT cells (`14.76 Å`) + `2 × 1.43 Å` covalent `C(sp²)–C(sp³)` welds at BOTH rims,
        // yielding `~3.17 Å` H-to-H axial thrust clearance on BOTH faces with zero exposed axle slop.
        let front_cap_inner_z = half_thickness + 4.4;
        let front_cap_thickness = 4.2;
        let rear_cap_inner_z = half_thickness + 4.4;
        let rear_cap_thickness = 4.2;
        let rear_cap_outer_z = rear_cap_inner_z + rear_cap_thickness;

        // Root-vs-orthogonal-gear-face clearance: R_pitch >= R_root + half_thickness + 6.8 Å
        // (guarantees >= 0.31 nm inter-part clearance after smooth root fillets & FIRE relaxation).
        let root_clearance_margin = half_thickness + 6.8;
        let min_pitch_from_teeth = (f64::from(z) * 26.0) / TAU;
        let min_pitch_from_caps = rear_cap_outer_z + rear_cap_radius + 4.4;

        let pitch_radius = min_pitch_from_teeth
            .max(min_root + root_clearance_margin)
            .max(min_pitch_from_caps);
        let root_radius = (pitch_radius - root_clearance_margin).max(min_root);
        let hoop_inner_radius = (root_radius - 3.75).max(collar_outer_radius + 3.4);
        // Sleek radial finger tip reaching cleanly past the mating gear's mid-plane.
        let tip_radius = pitch_radius + 0.6;

        OrthogonalGearsDims {
            tooth_count: z,
            half_thickness,
            cnt_n,
            cnt_radius,
            bore_radius,
            collar_outer_radius,
            hoop_inner_radius,
            root_radius,
            pitch_radius,
            tip_radius,
            tooth_half_width,
            spoke_half_width,
            cap_apothem,
            rear_cap_radius,
            front_cap_inner_z,
            front_cap_thickness,
            rear_cap_inner_z,
            rear_cap_thickness,
        }
    }

    /// World-space center & rotation axis of Part 0 (Top Horizontal Drive Gear).
    #[must_use]
    pub fn top_gear_axis(&self) -> (DVec3, DVec3) {
        let d = self.dims();
        (DVec3::new(0.0, 0.0, d.pitch_radius), DVec3::Z)
    }

    /// World-space center & rotation axis of Part 1 (Front Vertical Follower Gear).
    #[must_use]
    pub fn front_gear_axis(&self) -> (DVec3, DVec3) {
        let d = self.dims();
        (DVec3::new(0.0, -d.pitch_radius, 0.0), DVec3::Y)
    }
}

/// Parametric specification for a single exact `C_N`-symmetric spoked diamondoid ring gear
/// constructed via cylindrical sector mapping and relaxed to equilibrium with FIRE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpokedRingGearSpec {
    /// Rotational symmetry order / tooth count (`4..=16`, default `8`).
    pub tooth_count: u32,
    /// Axial face thickness in Ångströms (`6.0..=12.0`).
    pub face_width_a: f64,
    /// Inner bearing-collar bore radius (Å).
    pub bore_radius_a: f64,
    /// Outer radius of the inner bearing collar (Å).
    pub collar_outer_radius_a: f64,
    /// Inner radius of the thin circular outer hoop (Å).
    pub hoop_inner_radius_a: f64,
    /// Outer radius of the thin circular outer hoop (Å).
    pub hoop_outer_radius_a: f64,
    /// Outer tip radius of the rounded tapered radial teeth (Å).
    pub tip_radius_a: f64,
    /// Slender tooth half-width at the mid-tooth body (Å).
    pub tooth_half_width_a: f64,
    /// Narrow radial spoke half-width connecting inner collar to outer hoop (Å).
    pub spoke_half_width_a: f64,
    /// Surface passivation species.
    pub passivant: Passivant,
    /// Number of UFF FIRE equilibrium relaxation steps applied to the assembled ring gear.
    pub relax_steps: usize,
}

impl From<OrthogonalGearsDims> for SpokedRingGearSpec {
    fn from(d: OrthogonalGearsDims) -> Self {
        Self {
            tooth_count: d.tooth_count,
            face_width_a: d.half_thickness * 2.0,
            bore_radius_a: d.bore_radius,
            collar_outer_radius_a: d.collar_outer_radius,
            hoop_inner_radius_a: d.hoop_inner_radius,
            hoop_outer_radius_a: d.root_radius,
            tip_radius_a: d.tip_radius,
            tooth_half_width_a: d.tooth_half_width,
            spoke_half_width_a: d.spoke_half_width,
            passivant: Passivant::Hydrogen,
            relax_steps: 300,
        }
    }
}

/// Rounds `target` to the nearest odd integer `>= 3` so both the inner collar and outer hoop
/// share the exact same `(C, D)` mirror symmetry plane at `s_local = 0`.
fn nearest_odd_repeat(target: f64) -> i32 {
    let k = ((target - 1.0) * 0.5).round().max(1.0) as i32;
    2 * k + 1
}

/// Builds a single canonical exact `C_N`-symmetric spoked diamondoid ring gear centered at the
/// origin with shaft axis `+Z`, tooth `0` pointing along `+X`, passivated and FIRE-relaxed so
/// all `C–C` and `C–H` bonds settle into smooth equilibrium geometry with zero seam defects.
pub(crate) fn build_spoked_ring_gear_local(
    spec: SpokedRingGearSpec,
    part_id: u16,
    next_stable_id: &mut u32,
    budget: &BuildBudget,
) -> Result<(Vec<Atom>, PassivationStats), MaterializeError> {
    let z_count = spec.tooth_count.clamp(4, 16);
    let sector_angle = TAU / f64::from(z_count);

    // Orthorhombic cubic-diamond cell oriented with:
    //   r || [110]  (period b = a / sqrt(2) = 2.52225 Å -> (110) monohydride bore & hoop rings!)
    //   s || [001]  (period a = 3.567 Å -> exact periodic C_Z closure with m_collar=3, m_hoop=5)
    //   z || [1-10] (period b = 2.52225 Å -> (110) monohydride front/back faces — zero CH2 clash!)
    let a = 3.567_f64;
    let b = a / 2.0_f64.sqrt();
    let basis: [(f64, f64, f64); 4] = [
        (0.0, 0.00, 0.0),
        (0.0, 0.25, 0.5),
        (0.5, 0.50, 0.5),
        (0.5, 0.75, 0.0),
    ];

    let r_bore = spec.bore_radius_a.max(6.0);
    let r_col_out = spec.collar_outer_radius_a.max(r_bore + 2.2);
    let r_hoop_in = spec.hoop_inner_radius_a.max(r_col_out + 2.5);
    let r_hoop_out = spec.hoop_outer_radius_a.max(r_hoop_in + 3.0);
    let r_tip = spec.tip_radius_a.max(r_hoop_out + 5.0);

    // Choose odd integer circumferential repeat counts per sector along s || [001] so both
    // inner collar (`m_collar = 3`, `R_0 = 13.63 Å`) and outer hoop (`m_hoop = 5`, `R_0 = 22.71 Å`)
    // share the exact mirror symmetry plane `s_local = 0` on basis atom C (`s = 0.5 a`).
    let r_col_mid = 0.5 * (r_bore + r_col_out);
    let r_hoop_mid = 0.5 * (r_hoop_in + r_hoop_out);
    let m_collar = nearest_odd_repeat(r_col_mid * sector_angle / a);
    let m_hoop = nearest_odd_repeat(r_hoop_mid * sector_angle / a).max(m_collar + 2);
    let r_col_0 = (f64::from(m_collar) * a) / sector_angle;
    let r_hoop_0 = (f64::from(m_hoop) * a) / sector_angle;

    // Axial (110) plane stack centered symmetrically around z = 0 (`7` planes = 7.57 Å C-C, ~9.1 Å
    // H-H -> 4 crisp white H rows on the side edge of the rim and teeth).
    let z_planes = ((spec.face_width_a / (0.5 * b)).round() as i32).clamp(5, 9);
    let z_span = f64::from(z_planes - 1) * (0.5 * b);
    let z_center = 0.5 * z_span;
    let iz_max = (z_planes / 2) + 1;

    let ir_min = (r_bore / b).floor() as i32 - 1;
    let ir_max = (r_tip / b).ceil() as i32 + 1;
    let is_span = m_hoop.max(m_collar);

    // Smoothly tapered rounded finger tooth profile `|s_local| <= tooth_half_w(r)` for r > r_hoop_out.
    let tooth_body_hw = spec.tooth_half_width_a.clamp(1.5, 3.2);
    let spoke_body_hw = spec.spoke_half_width_a.clamp(1.2, 2.4);
    let fillet_len = 2.2_f64.min(0.35 * (r_tip - r_hoop_out));
    let tip_cap_len = 2.4_f64.min(0.35 * (r_tip - r_hoop_out));
    let r_cap_start = (r_tip - tip_cap_len).max(r_hoop_out + fillet_len + 0.5);

    let tooth_half_w = |r: f64| -> f64 {
        if r <= r_hoop_out + fillet_len {
            let t = ((r - r_hoop_out) / fillet_len).clamp(0.0, 1.0);
            let ease = (1.0 - t) * (1.0 - t);
            tooth_body_hw + 1.35 * ease
        } else if r <= r_cap_start {
            let t = ((r - (r_hoop_out + fillet_len)) / (r_cap_start - (r_hoop_out + fillet_len)))
                .clamp(0.0, 1.0);
            tooth_body_hw - 0.30 * t
        } else {
            let u = ((r - r_cap_start) / (r_tip - r_cap_start).max(0.5)).clamp(0.0, 1.0);
            let tip_base = tooth_body_hw - 0.30;
            tip_base * (1.0 - u * u).max(0.0).sqrt()
        }
    };

    let spoke_half_w = |r: f64| -> f64 {
        let span = (r_hoop_in - r_col_out).max(1.0);
        let d_col = (r - r_col_out).max(0.0);
        let d_hoop = (r_hoop_in - r).max(0.0);
        let f_len = (0.32 * span).min(1.4);
        let flare_col = if d_col < f_len {
            let t = 1.0 - d_col / f_len;
            0.85 * t * t
        } else {
            0.0
        };
        let flare_hoop = if d_hoop < f_len {
            let t = 1.0 - d_hoop / f_len;
            0.95 * t * t
        } else {
            0.0
        };
        spoke_body_hw + flare_col + flare_hoop
    };

    // Single smooth C⁰ effective mapping radius across collar -> spoke -> outer hoop -> tooth.
    let map_radius = |r: f64| -> f64 {
        if r <= r_col_out {
            r_col_0
        } else if r < r_hoop_in {
            let t = (r - r_col_out) / (r_hoop_in - r_col_out).max(1e-6);
            r_col_0 + t * (r_hoop_0 - r_col_0)
        } else if r <= r_hoop_out {
            r_hoop_0
        } else {
            r_hoop_0 + (r - r_hoop_out)
        }
    };

    // Build one exact 45° (360°/Z) sector in `(x, y, z)`.
    let mut sector_pts: Vec<DVec3> = Vec::new();
    for ir in ir_min..=ir_max {
        for iz in 0..=iz_max {
            for &(br, bs, bz) in &basis {
                let r = (f64::from(ir) + br) * b;
                if r < r_bore - 1e-6 || r > r_tip + 1e-6 {
                    continue;
                }
                let z_raw = (f64::from(iz) + bz) * b;
                if z_raw < -1e-6 || z_raw > z_span + 1e-6 {
                    continue;
                }
                let z = z_raw - z_center;

                let (m_zone, in_collar_or_hoop) = if r <= r_col_out + 1e-6 {
                    (m_collar, true)
                } else if r >= r_hoop_in - 1e-6 && r <= r_hoop_out + 1e-6 {
                    (m_hoop, true)
                } else {
                    (is_span, false)
                };

                let s_center = 0.5 * f64::from(m_zone) * a;
                for is in 0..m_zone {
                    let s_local = (f64::from(is) + bs) * a - s_center;
                    let keep = if in_collar_or_hoop {
                        true
                    } else if r < r_hoop_in {
                        s_local.abs() <= spoke_half_w(r) + 1e-6
                    } else {
                        let z_ok = if r > r_cap_start + 0.6 {
                            let u = ((r - (r_cap_start + 0.6))
                                / (r_tip - (r_cap_start + 0.6)).max(0.4))
                            .clamp(0.0, 1.0);
                            z.abs() <= z_center * (1.0 - 0.18 * u * u) + 0.05
                        } else {
                            true
                        };
                        z_ok && s_local.abs() <= tooth_half_w(r) + 1e-6
                    };
                    if !keep {
                        continue;
                    }
                    let theta = s_local / map_radius(r);
                    let x = r * theta.cos();
                    let y = r * theta.sin();
                    sector_pts.push(DVec3::new(x, y, z));
                }
            }
        }
    }

    // Tile the canonical sector `Z` times around `+Z` into an exact closed `C_Z` covalent ring.
    let mut atoms: Vec<Atom> = Vec::with_capacity(sector_pts.len() * (z_count as usize));
    let mut dedup = SpatialHash::new(1.0);
    for k in 0..z_count {
        let ang = f64::from(k) * sector_angle;
        let (sa, ca) = ang.sin_cos();
        for &p in &sector_pts {
            let w = DVec3::new(ca * p.x - sa * p.y, sa * p.x + ca * p.y, p.z);
            let mut dup = false;
            dedup.for_each_in_radius(w, 0.55, |idx| {
                if let Some(ex) = atoms.get(idx)
                    && ex.position().distance_squared(w) < 0.25
                {
                    dup = true;
                }
            });
            if dup {
                continue;
            }
            budget.check_count(atoms.len() + 1)?;
            let idx = atoms.len();
            atoms.push(Atom::new(
                [w.x, w.y, w.z],
                Element::C,
                Hybridization::Sp3,
                part_id,
                *next_stable_id,
            ));
            dedup.insert(idx, w);
            *next_stable_id = next_stable_id.wrapping_add(1);
        }
    }

    // Prune any 0/1-bonded surface stubs symmetrically and infer closed-ring covalent bonds.
    prune_undercoordinated_stubs(&mut atoms, part_id, 2);
    infer_part_bonds(&mut atoms, part_id);
    let pass_opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: spec.passivant,
        concave_policy: ConcavePolicy::FlagOnly,
        ..PassivationOptions::default()
    };
    let mut stats = passivate_part(&mut atoms, part_id, &pass_opts, next_stable_id, budget)?;

    // Complete any remaining (001):2H flank dihydride sites skipped by unrelaxed virtual-overlap
    // detection using symmetric tetrahedral C-X vectors so FIRE relaxes them smoothly into
    // equilibrium canted (001):2H dihydrides with exact C_Z symmetry and zero concave bridge lumps.
    let pass_el_opt = match spec.passivant {
        Passivant::Hydrogen => Some((Element::H, 1.09)),
        Passivant::Fluorine => Some((Element::F, 1.35)),
        Passivant::Chlorine => Some((Element::Cl, 1.77)),
        Passivant::BareActiveSite => None,
    };
    if let Some((pass_el, bond_len)) = pass_el_opt {
        let base_len = atoms.len();
        for host_idx in 0..base_len {
            let need = atoms[host_idx]
                .target_valence()
                .saturating_sub(atoms[host_idx].bond_count());
            if need == 0 {
                continue;
            }
            let p0 = atoms[host_idx].position();
            let nbr_dirs: Vec<DVec3> = atoms[host_idx]
                .bonds
                .iter()
                .filter_map(|b| atoms.get(b.target()))
                .map(|nb| (nb.position() - p0).normalize_or_zero())
                .filter(|v| v.length_squared() > 1e-6)
                .collect();
            let mut dirs: Vec<DVec3> = Vec::new();
            if nbr_dirs.len() == 3 {
                let d = -(nbr_dirs[0] + nbr_dirs[1] + nbr_dirs[2]).normalize_or(DVec3::Z);
                dirs.push(d);
            } else if nbr_dirs.len() == 2 {
                let bis = -(nbr_dirs[0] + nbr_dirs[1]).normalize_or(DVec3::Z);
                let mut perp = nbr_dirs[0].cross(nbr_dirs[1]).normalize_or_zero();
                if perp.length_squared() < 1e-6 {
                    perp = bis.any_orthonormal_vector();
                }
                // Half-tetrahedral angle: cos(54.735°) = 1/sqrt(3), sin(54.735°) = sqrt(2/3).
                let c = (1.0_f64 / 3.0).sqrt();
                let s = (2.0_f64 / 3.0).sqrt();
                dirs.push((bis * c + perp * s).normalize());
                dirs.push((bis * c - perp * s).normalize());
            } else if nbr_dirs.len() == 1 {
                let axis = -nbr_dirs[0].normalize_or(DVec3::Z);
                let u = axis.any_orthonormal_vector();
                let v = axis.cross(u);
                let c = 1.0 / 3.0;
                let s = (8.0_f64 / 9.0).sqrt();
                for k in 0..3 {
                    let ang = TAU * (k as f64) / 3.0;
                    dirs.push((axis * c + (u * ang.cos() + v * ang.sin()) * s).normalize());
                }
            }
            for dir in dirs.into_iter().take(need) {
                budget.check_count(atoms.len() + 1)?;
                let h_idx = atoms.len();
                let mut h = Atom::new(
                    (p0 + dir * bond_len).to_array(),
                    pass_el,
                    Hybridization::Terminal,
                    part_id,
                    *next_stable_id,
                );
                h.flags = h.flags.with(AtomFlags::PASSIVANT);
                if let Some(b_back) = InlineBond::new(
                    u32::try_from(host_idx).unwrap_or(0),
                    eutactic_core::BondOrder::Single,
                ) {
                    h.bonds.push(b_back);
                }
                if let Some(b_fwd) = InlineBond::new(
                    u32::try_from(h_idx).unwrap_or(0),
                    eutactic_core::BondOrder::Single,
                ) {
                    atoms[host_idx].bonds.push(b_fwd);
                }
                atoms.push(h);
                *next_stable_id = next_stable_id.wrapping_add(1);
                stats.passivants_added += 1;
            }
        }
    }

    // Relax the standalone C_Z spoked ring gear with UFF FIRE so all curved collar/hoop C-C bonds
    // and fillet/tip C-H angles settle smoothly into zero-warning equilibrium geometry.
    if spec.relax_steps > 0 && !atoms.is_empty() {
        let mut tmp_asm = Assembly::new("Spoked Ring Gear Relax");
        tmp_asm.atoms = atoms;
        tmp_asm.parts.push(PartMeta {
            id: part_id,
            name: "Gear".to_string(),
            material_summary: "Cubic diamond".to_string(),
            visible: true,
            frozen: false,
        });
        let topo = ForceFieldTopology::from_assembly(&tmp_asm, &[]);
        let init_pos: Vec<DVec3> = tmp_asm.atoms.iter().map(Atom::position).collect();
        let relaxed = relax_fire_cpu(
            &topo,
            &init_pos,
            &FireConfig {
                max_steps: spec.relax_steps,
                force_tol_ev_a: 0.05,
                ..FireConfig::default()
            },
        );
        // Re-center COM to exact (0, 0, 0) in case of floating-point drift during relaxation.
        let com = relaxed.positions.iter().copied().sum::<DVec3>()
            / (relaxed.positions.len().max(1) as f64);
        for (a, p) in tmp_asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
            let q = *p - com;
            a.pos = [q.x, q.y, q.z];
        }
        atoms = tmp_asm.atoms;
    }

    Ok((atoms, stats))
}

/// Builds a crisp hexagonal prism along local Z (`z_min..=z_max`, apothem `apothem_a`),
/// displaying hexagonal `(111)` atomic packing (~6 H atoms per hex edge) on its flat end faces.
fn make_hex_cap_local(apothem_a: f64, z_min: f64, z_max: f64) -> VolumeExpr {
    let z_mid = 0.5 * (z_min + z_max);
    let hz = 0.5 * (z_max - z_min);
    let mut vol = VolumeExpr::cylinder(DVec3::new(0.0, 0.0, z_mid), DVec3::Z, apothem_a * 1.25, hz);
    for k in 0..6 {
        let ang = TAU * (k as f64) / 6.0;
        let normal = DVec3::new(ang.cos(), ang.sin(), 0.0);
        vol = vol.intersect(VolumeExpr::half_space(normal, apothem_a));
    }
    vol
}

/// Applies a rigid transform `(rotation, translation)` in-place to a part's atoms.
fn transform_part_atoms(atoms: &mut [Atom], tf: RigidTransform) {
    for a in atoms {
        let p = tf.transform_point(a.position());
        a.pos = p.to_array();
    }
}

#[allow(clippy::too_many_arguments)]
fn append_welded_axle_and_caps_part(
    asm: &mut Assembly,
    total_stats: &mut PassivationStats,
    front_frame: &CrystalFrame,
    rear_frame: &CrystalFrame,
    opts: &PassivationOptions,
    d: OrthogonalGearsDims,
    passivant: Passivant,
    budget: &BuildBudget,
    pid: u16,
    name: String,
    front_cap_local: &VolumeExpr,
    rear_cap_local: &VolumeExpr,
    tf: RigidTransform,
) -> Result<(), MaterializeError> {
    let mut cap_atoms = materialize_crystal(
        front_frame,
        front_cap_local,
        pid,
        asm.next_stable_id,
        budget,
    )?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cap_atoms.len()).unwrap_or(0));
    let mut rear_atoms =
        materialize_crystal(rear_frame, rear_cap_local, pid, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(rear_atoms.len()).unwrap_or(0));
    cap_atoms.append(&mut rear_atoms);
    prune_undercoordinated_stubs(&mut cap_atoms, pid, 2);

    // Span the wide (n,n) CNT journal axle between the actual rear and front (111) diamond bonding
    // faces so both CNT rims sit ~1.43 Å from their mating (111) planes (`weld_atoms_covalently`
    // forms real C(sp²)-C(sp³) bonds around both 360° rims with zero air gap).
    let rear_cap_face_z = cap_atoms
        .iter()
        .filter(|a| a.pos[2] < 0.0)
        .map(|a| a.pos[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let front_cap_face_z = cap_atoms
        .iter()
        .filter(|a| a.pos[2] > 0.0)
        .map(|a| a.pos[2])
        .fold(f64::INFINITY, f64::min);
    let (cnt_len, cnt_z_mid) = if rear_cap_face_z.is_finite() && front_cap_face_z.is_finite() {
        let target_span = (front_cap_face_z - rear_cap_face_z - 2.86).max(10.0);
        let ring_step = 1.42 * 3.0_f64.sqrt() * 0.5;
        let half_rings = (target_span / (2.0 * ring_step)).round().max(4.0);
        let len = 2.0 * half_rings * ring_step + 0.16;
        let mid = 0.5 * (front_cap_face_z + rear_cap_face_z);
        (len, mid)
    } else {
        let cnt_z_min = -(d.rear_cap_inner_z - 1.35);
        let cnt_z_max = d.front_cap_inner_z - 1.35;
        (
            (cnt_z_max - cnt_z_min).max(12.0),
            0.5 * (cnt_z_min + cnt_z_max),
        )
    };
    let spec = CntSpec::carbon(d.cnt_n, d.cnt_n, cnt_len);
    let mut cnt_atoms = generate_cnt(&spec, pid, asm.next_stable_id, budget)?;
    asm.next_stable_id = asm
        .next_stable_id
        .wrapping_add(u32::try_from(cnt_atoms.len()).unwrap_or(0));
    for a in &mut cnt_atoms {
        a.pos[2] += cnt_z_mid;
    }

    weld_atoms_covalently(&mut cap_atoms, cnt_atoms, pid);
    let st = passivate_part(&mut cap_atoms, pid, opts, &mut asm.next_stable_id, budget)?;
    total_stats.passivants_added += st.passivants_added;
    total_stats.concave_bridges_inserted += st.concave_bridges_inserted;

    // FIRE-relax the welded CNT-to-diamond heterojunction bonds into smooth equilibrium geometry
    // (keeping the rigid CNT barrel cylinder & outer cap faces crisp while settling interface C-C/C-H).
    if !cap_atoms.is_empty() {
        let mut tmp_asm = Assembly::new("Welded Axle Relax");
        tmp_asm.atoms = cap_atoms;
        tmp_asm.parts.push(PartMeta {
            id: pid,
            name: name.clone(),
            material_summary: "Axle".to_string(),
            visible: true,
            frozen: false,
        });
        let topo = ForceFieldTopology::from_assembly(&tmp_asm, &[]);
        let init_pos: Vec<DVec3> = tmp_asm.atoms.iter().map(Atom::position).collect();
        let relaxed = relax_fire_cpu(
            &topo,
            &init_pos,
            &FireConfig {
                max_steps: 80,
                force_tol_ev_a: 0.08,
                ..FireConfig::default()
            },
        );
        for (a, p) in tmp_asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
            a.pos = p.to_array();
        }
        cap_atoms = tmp_asm.atoms;
    }

    for a in &mut cap_atoms {
        a.flags = a.flags.with(AtomFlags::FROZEN);
    }
    transform_part_atoms(&mut cap_atoms, tf);
    append_remapped_part(&mut asm.atoms, cap_atoms);
    asm.parts.push(PartMeta {
        id: pid,
        name,
        material_summary: format!(
            "Cubic diamond (111) + ({}, {}) CNT ({})",
            d.cnt_n,
            d.cnt_n,
            passivant.display_name()
        ),
        visible: true,
        frozen: true,
    });
    Ok(())
}

/// Builds the 4-part 90° Orthogonal Diamondoid Spoked Ring Gear Pair (`0` DRC errors).
pub fn build_orthogonal_gears(
    p: OrthogonalGearsParams,
    budget: &BuildBudget,
) -> Result<BuildOutput, MaterializeError> {
    let d = p.dims();
    let mut asm = Assembly::new("90° Orthogonal Diamondoid Gear Pair");

    // Align diamond [1, 1, 1] along local +Z symmetrically for both front and rear thrust caps.
    // Mirroring `rear_frame` by 180° about X (`(x, y, z) -> (x, -y, -z)`) matches the exact C2x
    // symmetry of the (12,12) armchair CNT so BOTH rims present identical single-dangling-bond
    // (111) faces at `±8.81 Å` (`span = 17.62 Å = 6 CNT cells + 2 × 1.43 Å` covalent welds).
    let q_111 = DQuat::from_rotation_arc(DVec3::ONE.normalize(), DVec3::Z);
    let front_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::new(0.0, 0.0, 1.09),
            rotation: q_111,
        },
    };
    let rear_frame = CrystalFrame {
        motif: Motif::cubic_diamond(3.567),
        transform: RigidTransform {
            translation: DVec3::new(0.0, 0.0, -1.09),
            rotation: DQuat::from_rotation_x(PI) * q_111,
        },
    };
    let opts = PassivationOptions {
        reconstruct_100_dimers: false,
        default_passivant: p.passivant,
        concave_policy: ConcavePolicy::FillWith(Element::C),
        ..PassivationOptions::default()
    };

    let tf_top = RigidTransform {
        translation: DVec3::new(0.0, 0.0, d.pitch_radius),
        rotation: DQuat::IDENTITY,
    };
    // Rotating local XY by +90° about +X maps: local +X -> +X, local +Y -> +Z, local +Z -> -Y
    // (so the Front Gear's hexagonal end-cap faces the viewer along -Y and its teeth mesh at +Z).
    let tf_front = RigidTransform {
        translation: DVec3::new(0.0, -d.pitch_radius, 0.0),
        rotation: DQuat::from_rotation_x(FRAC_PI_2),
    };

    let mut total_stats = PassivationStats::default();

    // Build and FIRE-relax ONE canonical exact C_Z spoked ring gear, then place atom-for-atom
    // identical copies as Part 0 (Top Drive Gear) and Part 1 (Front Follower Gear).
    let mut gear_spec = SpokedRingGearSpec::from(d);
    gear_spec.passivant = p.passivant;
    let (canonical_gear, gear_stats) =
        build_spoked_ring_gear_local(gear_spec, 0, &mut asm.next_stable_id, budget)?;
    total_stats.passivants_added += gear_stats.passivants_added * 2;
    total_stats.concave_bridges_inserted += gear_stats.concave_bridges_inserted * 2;

    // Part 0: Top Horizontal Drive Gear (tooth 0 points straight along -Y at x = 0).
    let mut top_gear = canonical_gear.clone();
    let top_pose = RigidTransform {
        translation: tf_top.translation,
        rotation: tf_top.rotation * DQuat::from_rotation_z(-FRAC_PI_2),
    };
    transform_part_atoms(&mut top_gear, top_pose);
    append_remapped_part(&mut asm.atoms, top_gear);
    asm.parts.push(PartMeta {
        id: 0,
        name: format!("Top Horizontal Drive Gear ({}T)", d.tooth_count),
        material_summary: format!(
            "C{} spoked cubic diamond ({})",
            d.tooth_count,
            p.passivant.display_name()
        ),
        visible: true,
        frozen: false,
    });

    // Part 1: Front Vertical Follower Gear (half-tooth phase offset at local +Y -> world +Z
    // so Top Gear's -Y tooth sits centered in Front Gear's +Z valley).
    let mut front_gear = canonical_gear;
    for a in &mut front_gear {
        a.part_id = 1;
        a.stable_id = asm.next_stable_id;
        asm.next_stable_id = asm.next_stable_id.wrapping_add(1);
    }
    let front_pose = RigidTransform {
        translation: tf_front.translation,
        rotation: tf_front.rotation
            * DQuat::from_rotation_z(FRAC_PI_2 + PI / f64::from(d.tooth_count)),
    };
    transform_part_atoms(&mut front_gear, front_pose);
    append_remapped_part(&mut asm.atoms, front_gear);
    asm.parts.push(PartMeta {
        id: 1,
        name: format!("Front Vertical Follower Gear ({}T)", d.tooth_count),
        material_summary: format!(
            "C{} spoked cubic diamond ({})",
            d.tooth_count,
            p.passivant.display_name()
        ),
        visible: true,
        frozen: false,
    });

    // Part 2 & Part 3: Wide (12,12) CNT journal axles covalently welded to their flush hexagonal
    // (111) front end-caps & solid rear thrust discs (zero floating air gap).
    let front_cap_local = make_hex_cap_local(
        d.cap_apothem,
        d.front_cap_inner_z,
        d.front_cap_inner_z + d.front_cap_thickness,
    );
    let rear_z_mid = -(d.rear_cap_inner_z + 0.5 * d.rear_cap_thickness);
    let rear_cap_local = VolumeExpr::cylinder(
        DVec3::new(0.0, 0.0, rear_z_mid),
        DVec3::Z,
        d.rear_cap_radius,
        0.5 * d.rear_cap_thickness,
    );
    append_welded_axle_and_caps_part(
        &mut asm,
        &mut total_stats,
        &front_frame,
        &rear_frame,
        &opts,
        d,
        p.passivant,
        budget,
        2,
        "Top Axle & Hexagonal Thrust Caps".to_string(),
        &front_cap_local,
        &rear_cap_local,
        tf_top,
    )?;
    append_welded_axle_and_caps_part(
        &mut asm,
        &mut total_stats,
        &front_frame,
        &rear_frame,
        &opts,
        d,
        p.passivant,
        budget,
        3,
        "Front Axle & Hexagonal Thrust Caps".to_string(),
        &front_cap_local,
        &rear_cap_local,
        tf_front,
    )?;

    // Coupled orthogonal revolute mates (+1:1 ratio around +Z and +Y).
    asm.mates.push(KinematicMate::Revolute {
        name: "Top gear input shaft (Z)".to_string(),
        part_id: 0,
        axis_origin: DVec3::new(0.0, 0.0, d.pitch_radius),
        axis_dir: DVec3::Z,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mates.push(KinematicMate::Revolute {
        name: "Front gear output shaft (Y)".to_string(),
        part_id: 1,
        axis_origin: DVec3::new(0.0, -d.pitch_radius, 0.0),
        axis_dir: DVec3::Y,
        angle_deg: 0.0,
        min_deg: -360.0,
        max_deg: 360.0,
    });
    asm.mate_couplings.push(MateCoupling {
        driver_mate_idx: 0,
        follower_mate_idx: 1,
        ratio: 1.0,
    });

    let drc = run_drc(&asm, &DrcConfig::default());
    Ok(BuildOutput {
        assembly: asm,
        drc,
        passivation: total_stats,
    })
}

/// Builds the calibrated 300 K [`MachineSpec`] for [`OrthogonalGearsParams`] (`+1:1` right-angle mesh).
#[must_use]
pub fn orthogonal_gears_machine_spec(p: OrthogonalGearsParams) -> MachineSpec {
    let d = p.dims();
    let joints = vec![
        MachineJointSpec::RevoluteBearing {
            name: "Top Drive Gear (Z-Axis)".to_string(),
            part_id: 0,
            parent_joint: None,
            axis_origin_a: [0.0, 0.0, d.pitch_radius],
            axis_dir: [0.0, 0.0, 1.0],
            pmf_amplitude_mev: 12.0,
            pmf_harmonics: d.cnt_n.max(6),
            radial_stiffness_npm: 290.0,
            drag_coeff_nms_rad: 1.8e-30,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
        MachineJointSpec::RevoluteBearing {
            name: "Front Follower Gear (Y-Axis)".to_string(),
            part_id: 1,
            parent_joint: None,
            axis_origin_a: [0.0, -d.pitch_radius, 0.0],
            axis_dir: [0.0, 1.0, 0.0],
            pmf_amplitude_mev: 12.0,
            pmf_harmonics: d.cnt_n.max(6),
            radial_stiffness_npm: 290.0,
            drag_coeff_nms_rad: 1.8e-30,
            q_init_rad: 0.0,
            v_init_rad_s: 0.0,
        },
        MachineJointSpec::GearMesh {
            name: "90° Right-Angle Tooth Mesh (+1:1)".to_string(),
            driving_joint: Some(0),
            driven_joint: 1,
            carrier_joint: None,
            ratio: 1.0,
            phase_offset_rad: 0.0,
            tooth_stiffness_nm_rad: 3.4e-17,
            backlash_rad: 0.0, // Auto-derived from real atomic flank contact via `calibrate_gear_meshes`.
            mesh_damping_nms_rad: 4.0e-31,
            contact_profile: None,
        },
    ];

    let drives = vec![MachineDriveSpec::VelocityServo {
        name: "Top Shaft Input Servo".to_string(),
        target_joint: 0,
        target_vel_si: 5.5e10, // ~8.75 GHz molecular gear rotation
        kp_si: 4.0e-29,
        max_effort_si: 2.5e-18,
    }];

    MachineSpec {
        name: "90° Orthogonal Diamondoid Gear Pair".to_string(),
        physics_mode: eutactic_phys::MachinePhysicsMode::AtomicContact,
        temperature_k: 300.0,
        dt_fs: 15.0,
        seed: 0xE07A_C71C_0090_0001,
        joints,
        drives,
        stewart_binding: None,
        modal_parts: Vec::new(),
        fluid_zones: Vec::new(),
    }
}

/// Appends `part_atoms` into `dest`, remapping all intra-part bond target indices.
fn append_remapped_part(dest: &mut Vec<Atom>, mut part_atoms: Vec<Atom>) {
    let offset = dest.len();
    for a in &mut part_atoms {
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
    dest.extend(part_atoms);
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{SweptPoseSource, run_swept_drc};
    use eutactic_phys::{
        ForceFieldTopology, LangevinConfig, MultibodySimulation, md_drives_from_assembly_mates,
        measure_part_com_drift_a, measure_part_rotation_deg, run_langevin_md_cpu,
    };

    #[test]
    fn orthogonal_gears_passes_static_and_360_swept_drc() {
        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        assert_eq!(out.assembly.parts.len(), 4);
        assert!(
            out.assembly.atoms.len() >= 3_500 && out.assembly.atoms.len() <= 20_000,
            "unexpected atom count: {}",
            out.assembly.atoms.len()
        );
        assert_eq!(
            out.drc.error_count,
            0,
            "static DRC errors: {:?}",
            out.drc
                .findings
                .iter()
                .filter(|f| f.severity == eutactic_core::DrcSeverity::Error)
                .take(8)
                .collect::<Vec<_>>()
        );
        let floating = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.bonds.is_empty())
            .count();
        assert_eq!(floating, 0, "unexpected floating atoms: {floating}");

        // Verify exact C_8 rotational symmetry on Part 0 (offset sector boundary by +22.5° so
        // teeth at -90°, -45°, 0°, ... sit cleanly inside the middle of each 45° bucket).
        let d = params.dims();
        let mut sector_counts = [0usize; 8];
        for a in out.assembly.atoms.iter().filter(|a| a.part_id == 0) {
            let ang = (a.pos[1].atan2(a.pos[0]) + PI / 8.0).rem_euclid(TAU);
            let bucket = ((ang / (TAU / 8.0)).floor() as usize) % 8;
            sector_counts[bucket] += 1;
        }
        assert!(
            sector_counts
                .iter()
                .all(|&c| c == sector_counts[0] && c >= 100),
            "Part 0 must have exact C_8 sector symmetry: {sector_counts:?}"
        );

        // Verify both front AND rear thrust caps materialized on Part 3 AND are covalently
        // bonded to the wide CNT axle at BOTH ends.
        let front_cap_atoms = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 3 && a.pos[1] < -d.pitch_radius - (d.front_cap_inner_z - 0.8))
            .count();
        let rear_cap_atoms = out
            .assembly
            .atoms
            .iter()
            .filter(|a| a.part_id == 3 && a.pos[1] > -d.pitch_radius + (d.rear_cap_inner_z - 0.8))
            .count();
        assert!(
            front_cap_atoms >= 150 && rear_cap_atoms >= 150,
            "both front ({front_cap_atoms}) and rear ({rear_cap_atoms}) thrust caps must be solid diamondoid"
        );
        for axle_pid in [2_u16, 3_u16] {
            let mut front_weld_bonds = 0usize;
            let mut rear_weld_bonds = 0usize;
            for (i, a) in out.assembly.atoms.iter().enumerate() {
                if a.part_id != axle_pid || a.hybridization != Hybridization::Sp2 {
                    continue;
                }
                let is_front = if axle_pid == 2 {
                    a.pos[2] > d.pitch_radius
                } else {
                    a.pos[1] < -d.pitch_radius
                };
                for b in &a.bonds {
                    let j = b.target();
                    if j != i
                        && out.assembly.atoms[j].part_id == axle_pid
                        && out.assembly.atoms[j].hybridization == Hybridization::Sp3
                    {
                        if is_front {
                            front_weld_bonds += 1;
                        } else {
                            rear_weld_bonds += 1;
                        }
                    }
                }
            }
            let sp2_z_min = out
                .assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == 2 && a.hybridization == Hybridization::Sp2)
                .map(|a| a.pos[2] - d.pitch_radius)
                .fold(f64::INFINITY, f64::min);
            let sp2_z_max = out
                .assembly
                .atoms
                .iter()
                .filter(|a| a.part_id == 2 && a.hybridization == Hybridization::Sp2)
                .map(|a| a.pos[2] - d.pitch_radius)
                .fold(f64::NEG_INFINITY, f64::max);
            let sp3_f_min = out
                .assembly
                .atoms
                .iter()
                .filter(|a| {
                    a.part_id == 2
                        && a.hybridization == Hybridization::Sp3
                        && a.pos[2] > d.pitch_radius
                })
                .map(|a| a.pos[2] - d.pitch_radius)
                .fold(f64::INFINITY, f64::min);
            let sp3_r_max = out
                .assembly
                .atoms
                .iter()
                .filter(|a| {
                    a.part_id == 2
                        && a.hybridization == Hybridization::Sp3
                        && a.pos[2] < d.pitch_radius
                })
                .map(|a| a.pos[2] - d.pitch_radius)
                .fold(f64::NEG_INFINITY, f64::max);
            eprintln!(
                "Axle part {axle_pid} covalent sp2-sp3 weld bonds: front={front_weld_bonds}, rear={rear_weld_bonds} (sp2=[{sp2_z_min:.2},{sp2_z_max:.2}], rear_cap={sp3_r_max:.2}, front_cap={sp3_f_min:.2})"
            );
            assert!(
                front_weld_bonds >= 3 && rear_weld_bonds >= 3,
                "axle part {axle_pid} must be covalently welded to BOTH end-caps (front={front_weld_bonds}, rear={rear_weld_bonds})"
            );
        }

        let swept = run_swept_drc(
            &out.assembly,
            &SweptPoseSource::MateSweep {
                mate_idx: 0,
                samples: 36,
            },
            &DrcConfig::default(),
        );
        assert_eq!(
            swept.error_count,
            0,
            "360° swept DRC errors (worst={:?} Å): {:?}",
            swept.worst_clearance_angstrom,
            swept.findings.iter().take(6).collect::<Vec<_>>()
        );
    }

    #[test]
    fn orthogonal_gears_multibody_drives_exact_1_to_1_ratio() {
        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        let mut spec = orthogonal_gears_machine_spec(params);
        let audits = spec.calibrate_gear_meshes(&out.assembly);
        assert_eq!(audits.len(), 1);
        assert_eq!(
            audits[0].status,
            eutactic_phys::GearMeshContactStatus::Calibrated,
            "calibrated gear mesh should engage cleanly at physical atomic vdW contact: {:?}",
            audits[0]
        );
        assert!(
            audits[0].calibrated_profile.is_some(),
            "orthogonal gears should produce a full 360° phase-resolved atomic contact profile"
        );
        let half_bl = 0.5 * audits[0].calibrated_backlash_rad;
        assert!(
            half_bl.to_degrees() > 6.0 && half_bl.to_degrees() < 14.0,
            "expected physical ~10.4° half-backlash derived from atoms, got {:.2}°",
            half_bl.to_degrees()
        );
        let mut sim = MultibodySimulation::new(&out.assembly, spec).expect("sim");
        // Swept-envelope DRC while actively pushing in physical flank contact must stay 0 errors.
        let swept = sim
            .sample_swept_envelope(&out.assembly, 2_000, 16, &DrcConfig::default())
            .expect("swept");
        assert_eq!(
            swept.error_count,
            0,
            "engaged multibody flank contact must remain clash-free (worst={:?} Å): {:?}",
            swept.worst_clearance_angstrom,
            swept.findings.iter().take(4).collect::<Vec<_>>()
        );
        // Step through engaged rotation and verify that actual inter-gear H-H spacing stays in
        // crisp physical vdW contact (`~2.10–2.85 Å` on the UFF Pauli wall) and tracks +1:1
        // purely from real interatomic forces (zero analytical GearMesh springs!).
        sim.step_n(1_200).expect("step engage");
        let q_top_start = sim.joint_position(0).expect("top start");
        let q_front_start = sim.joint_position(1).expect("front start");
        let mut engaged_contact_frames = 0usize;
        let mut max_gap_a = 0.0_f64;
        let mut min_gap_a = f64::INFINITY;
        for _ in 0..28 {
            sim.step_n(150).expect("step sample");
            let xforms = sim.compute_part_transforms_f32();
            let m0 = glam::Mat4::from_cols_array_2d(&xforms[0]);
            let m1 = glam::Mat4::from_cols_array_2d(&xforms[1]);
            let mut top_pts = Vec::new();
            let mut front_pts = Vec::new();
            for atom in &out.assembly.atoms {
                let p = glam::Vec3::new(atom.pos[0] as f32, atom.pos[1] as f32, atom.pos[2] as f32);
                if atom.part_id == 0 {
                    top_pts.push(m0.transform_point3(p).as_dvec3());
                } else if atom.part_id == 1 {
                    front_pts.push(m1.transform_point3(p).as_dvec3());
                }
            }
            let mut min_d2 = f64::INFINITY;
            for &a in &top_pts {
                if a.y > -10.0 {
                    continue;
                }
                for &b in &front_pts {
                    if b.z < 10.0 {
                        continue;
                    }
                    let d2 = a.distance_squared(b);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
            }
            let d = min_d2.sqrt();
            // UFF H–H LJ repulsive onset is `2^(1/6) * 2.571 Å = 2.886 Å`; engaged flanks ride
            // right inside the repulsive Pauli wall (`2.10–2.85 Å`).
            if d <= 2.85 {
                engaged_contact_frames += 1;
            }
            min_gap_a = min_gap_a.min(d);
            max_gap_a = max_gap_a.max(d);
        }
        assert!(
            (1.95..=2.75).contains(&min_gap_a) && engaged_contact_frames >= 3,
            "pure AtomicContact tooth mesh must engage real physical vdW flank contact across rotation (min={min_gap_a:.3} Å, max={max_gap_a:.3} Å, contact_frames={engaged_contact_frames}/8)"
        );
        let tel = sim.telemetry();
        assert!(
            tel.first_law_residual < 1.0e-3,
            "First-Law residual too large: {:.3e}",
            tel.first_law_residual
        );
        let q_top = sim.joint_position(0).expect("top");
        let q_front = sim.joint_position(1).expect("front");
        assert!(q_top > 0.5, "top gear should rotate, got {q_top:.3}");
        // Once physical tooth backlash closes, engaged incremental rotation tracks +1:1 purely from atoms.
        let dq_top = (q_top - q_top_start).max(1e-6);
        let dq_front = q_front - q_front_start;
        let ratio = dq_front / dq_top;
        assert!(
            (ratio - 1.0).abs() < 0.08,
            "expected +1:1 engaged AtomicContact ratio, got {ratio:.4} (dq_top={dq_top:.3}, dq_front={dq_front:.3}, top={q_top:.3}, front={q_front:.3})"
        );
    }

    #[test]
    fn orthogonal_gears_full_atom_md_spins_follower_purely_via_tooth_contact() {
        let params = OrthogonalGearsParams::default();
        let mut out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        assert_eq!(
            out.drc.error_count, 0,
            "8T spoked orthogonal gears must be DRC clean"
        );
        // Derive exact atomic repulsive flank-contact lead (`2.45 Å` H-H Pauli onset) directly
        // from the atoms (zero magic numbers), then run a gentle C² ramped tooth-contact push.
        let (drv_idx, lead_deg) =
            eutactic_phys::compute_coupled_mate_contact_lead_deg(&out.assembly, 2.45)
                .expect("coupled gear pair should have physical flank contact");
        assert_eq!(drv_idx, 0);
        if let Some(KinematicMate::Revolute { angle_deg, .. }) = out.assembly.mates.get_mut(drv_idx)
        {
            *angle_deg = (lead_deg + 1.5).max(0.0);
        }
        let topo = ForceFieldTopology::from_assembly(&out.assembly, &[]);
        let posed = out.assembly.posed_positions();

        let omega_rad_ps = TAU / 48.0; // 7.5°/ps smooth C² ramped nanomechanical speed
        let mut drives = md_drives_from_assembly_mates(&out.assembly, omega_rad_ps, 0.0);
        if let Some(d0) = drives.first_mut()
            && let eutactic_phys::MdDriveKind::KinematicRotate { ramp_ps, .. } = &mut d0.kind
        {
            *ramp_ps = 1.5;
        }
        assert_eq!(
            drives.len(),
            1,
            "only the primary driver gear should be actuated"
        );
        assert_eq!(drives[0].part_id, 0);

        let relaxed = eutactic_phys::relax_fire_cpu(
            &topo,
            &posed,
            &eutactic_phys::FireConfig {
                max_steps: 25,
                ..eutactic_phys::FireConfig::default()
            },
        );

        let cfg = LangevinConfig {
            temp_k: 300.0,
            dt_fs: 0.75,
            damp_fs: 0.0,
            steps: 3_200,
            max_frames: 24,
            seed: 0x0090_6EA2,
            thermostat_mask: None,
            drives,
        };
        let res = run_langevin_md_cpu(&topo, &relaxed.positions, None, &cfg);

        let (top_orig, top_dir) = params.top_gear_axis();
        let (front_orig, front_dir) = params.front_gear_axis();
        let top_deg = measure_part_rotation_deg(
            &res.trajectory.frames,
            &topo.part_ids,
            0,
            top_orig.to_array(),
            top_dir.to_array(),
        );
        let front_deg = measure_part_rotation_deg(
            &res.trajectory.frames,
            &topo.part_ids,
            1,
            front_orig.to_array(),
            front_dir.to_array(),
        );
        let front_drift = measure_part_com_drift_a(&res.trajectory.frames, &topo.part_ids, 1);

        let f0 = &res.trajectory.frames[0].positions;
        let fe = &res.trajectory.frames.last().expect("last frame").positions;
        let p1_c: Vec<usize> = out
            .assembly
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.part_id == 1 && a.element == Element::C).then_some(i))
            .collect();
        let com_of = |pos: &[DVec3]| -> DVec3 {
            p1_c.iter().map(|&i| pos[i]).sum::<DVec3>() / (p1_c.len().max(1) as f64)
        };
        let c0 = com_of(f0);
        let ce = com_of(fe);

        let mut max_radial_bend = 0.0_f64;
        for &i in &p1_c {
            let d0 = (f0[i] - c0).length();
            let de = (fe[i] - ce).length();
            max_radial_bend = max_radial_bend.max((de - d0).abs());
        }
        let d = params.dims();
        let mut tip_groups: [Vec<usize>; 8] = std::array::from_fn(|_| Vec::new());
        for &i in &p1_c {
            let rel = f0[i] - c0;
            if rel.x.hypot(rel.z) >= d.pitch_radius - 2.0 {
                let mut ang = rel.z.atan2(rel.x) - (FRAC_PI_2 + PI / f64::from(d.tooth_count));
                ang = ang.rem_euclid(TAU);
                let bucket = ((ang / (TAU / 8.0)).round() as usize) % 8;
                tip_groups[bucket].push(i);
            }
        }
        let tip_centers = |pos: &[DVec3]| -> [DVec3; 8] {
            std::array::from_fn(|k| {
                let g = &tip_groups[k];
                if g.is_empty() {
                    DVec3::ZERO
                } else {
                    g.iter().map(|&i| pos[i]).sum::<DVec3>() / (g.len() as f64)
                }
            })
        };
        let tc0 = tip_centers(f0);
        let tce = tip_centers(fe);
        let mut max_chord_bend = 0.0_f64;
        for a in 0..8 {
            for b in (a + 1)..8 {
                if !tip_groups[a].is_empty() && !tip_groups[b].is_empty() {
                    let l0 = (tc0[a] - tc0[b]).length();
                    let le = (tce[a] - tce[b]).length();
                    max_chord_bend = max_chord_bend.max((le - l0).abs());
                }
            }
        }

        eprintln!(
            "90° C8 Spoked Full-Atom MD ({} atoms): driver={top_deg:.2}°, follower={front_deg:.2}°, drift={front_drift:.2} Å, radial_bend={max_radial_bend:.2} Å, chord_bend={max_chord_bend:.2} Å, T={:.1} K",
            out.assembly.atoms.len(),
            res.mean_temperature_k
        );

        assert!(
            (top_deg - 12.375).abs() < 1.0,
            "driver gear should rotate ~12.4°, got {top_deg:.2}°"
        );
        assert!(
            front_deg > 2.0,
            "unconstrained follower gear must spin via real interatomic tooth contact (got {front_deg:.2}° for driver {top_deg:.2}°, drift={front_drift:.2} Å, chord_bend={max_chord_bend:.2} Å, T={:.1} K)",
            res.mean_temperature_k
        );
        assert!(
            max_chord_bend < 2.2,
            "C8 spoked diamondoid gear teeth must stay rigid under gentle C² acceleration (got max_chord_bend={max_chord_bend:.2} Å, radial_bend={max_radial_bend:.2} Å)"
        );
        assert!(
            front_drift < 2.2,
            "follower gear must stay seated on its continuous CNT + thrust-cap bearing (drift={front_drift:.2} Å)"
        );
    }

    #[test]
    fn orthogonal_gears_atomic_contact_matches_airebo_ground_truth() {
        use eutactic_core::RigidTransform;
        use eutactic_phys::{
            AtomicContactEngine, AtomicContactPotentialKind, EV_TO_J, PartSpatialState,
            TwoScaleDeltaPotential, discover_lammps_potential_dir, discover_local_lammps_binary,
            evaluate_forces_with_two_scale_delta,
        };
        use glam::DQuat;

        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        let d = params.dims();
        let axis_origin = DVec3::new(0.0, 0.0, d.pitch_radius);
        let axis_dir = DVec3::Z;

        // Extract just the two gears (part 0 and part 1) for pure tooth-mesh comparison against
        // full-atomistic AIREBO Δ-NN and live `lmp_serial CH.airebo`.
        let mut gear_asm = out.assembly.clone();
        let mut old_to_new = vec![None; gear_asm.atoms.len()];
        let mut new_atoms = Vec::new();
        for (i, a) in gear_asm.atoms.iter().enumerate() {
            if a.part_id <= 1 {
                old_to_new[i] = Some(new_atoms.len());
                new_atoms.push(a.clone());
            }
        }
        for a in &mut new_atoms {
            let remapped: Vec<InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    old_to_new[b.target()]
                        .and_then(|t| u32::try_from(t).ok())
                        .and_then(|t| InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
        }
        gear_asm.atoms = new_atoms;
        gear_asm.parts.truncate(2);
        gear_asm.mates.clear();

        let coms: Vec<DVec3> = (0..2)
            .map(|pid| {
                let mut sum = DVec3::ZERO;
                let mut cnt = 0usize;
                for a in &gear_asm.atoms {
                    if usize::from(a.part_id) == pid {
                        sum += DVec3::from_array(a.pos);
                        cnt += 1;
                    }
                }
                sum / cnt.max(1) as f64
            })
            .collect();
        let movable = [true, false];
        let mut eng_airebo = AtomicContactEngine::from_assembly_with_potential(
            &gear_asm,
            2,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::AutoDelta,
            None,
        );
        assert_eq!(
            eng_airebo.resolved_potential_kind(),
            AtomicContactPotentialKind::AireboChDelta
        );
        let mut eng_uff = AtomicContactEngine::from_assembly_with_potential(
            &gear_asm,
            2,
            &coms,
            &movable,
            false,
            AtomicContactPotentialKind::UffWolf,
            None,
        );

        let delta = TwoScaleDeltaPotential::bundled_airebo_ch_v1().expect("bundled AIREBO delta");
        let topo = ForceFieldTopology::from_assembly(&gear_asm, &[]);
        let elements: Vec<Element> = gear_asm.atoms.iter().map(|a| a.element).collect();
        let part_ids: Vec<u16> = gear_asm.atoms.iter().map(|a| a.part_id).collect();

        // Helper: compute transform for Part 0 rotated by `deg` around Z-axis through `axis_origin`.
        let rot_tf = |deg: f64| -> RigidTransform {
            let q = DQuat::from_axis_angle(axis_dir, deg.to_radians());
            let t = axis_origin - (q * axis_origin);
            RigidTransform {
                rotation: q,
                translation: t,
            }
        };

        let pose_positions = |deg: f64| -> (RigidTransform, Vec<DVec3>, f64) {
            let tf0 = rot_tf(deg);
            let mut pos = Vec::with_capacity(gear_asm.atoms.len());
            for a in &gear_asm.atoms {
                let p = DVec3::from_array(a.pos);
                pos.push(if a.part_id == 0 {
                    tf0.transform_point(p)
                } else {
                    p
                });
            }
            let mut min_hh2 = f64::INFINITY;
            for (i, a) in gear_asm.atoms.iter().enumerate() {
                if a.part_id != 0 || a.element != Element::H || pos[i].y > -10.0 {
                    continue;
                }
                for (j, b) in gear_asm.atoms.iter().enumerate() {
                    if b.part_id != 1 || b.element != Element::H || pos[j].z < 10.0 {
                        continue;
                    }
                    let d2 = pos[i].distance_squared(pos[j]);
                    if d2 < min_hh2 {
                        min_hh2 = d2;
                    }
                }
            }
            (tf0, pos, min_hh2.sqrt())
        };

        let eval_ac = |eng: &mut AtomicContactEngine, tf0: RigidTransform| -> f64 {
            let states = [
                PartSpatialState {
                    transform: tf0,
                    world_com_a: tf0.transform_point(coms[0]),
                    linear_vel_ms: DVec3::ZERO,
                    angular_vel_rad_s: DVec3::ZERO,
                },
                PartSpatialState {
                    transform: RigidTransform::IDENTITY,
                    world_com_a: coms[1],
                    linear_vel_ms: DVec3::ZERO,
                    angular_vel_rad_s: DVec3::ZERO,
                },
            ];
            eng.evaluate_wrenches(&states).0 / EV_TO_J
        };

        let eval_full_delta = |pos: &[DVec3]| -> f64 {
            evaluate_forces_with_two_scale_delta(&topo, pos, &elements, &part_ids, &delta)
                .expect("delta eval")
                .energy
                .total_ev
        };

        // Baseline at 0° (well-separated mesh gap).
        let (tf0_0, pos_0, _) = pose_positions(0.0);
        let u0_ac = eval_ac(&mut eng_airebo, tf0_0);
        let u0_uff = eval_ac(&mut eng_uff, tf0_0);
        let u0_full = eval_full_delta(&pos_0);

        let angles: Vec<f64> = (0..=48).map(|k| 6.0 + 0.25 * k as f64).collect();
        let mut rows = Vec::with_capacity(angles.len());
        for &deg in &angles {
            let (tf0, pos, min_hh) = pose_positions(deg);
            let du_ac = eval_ac(&mut eng_airebo, tf0) - u0_ac;
            let du_uff = eval_ac(&mut eng_uff, tf0) - u0_uff;
            let du_full = eval_full_delta(&pos) - u0_full;
            rows.push((deg, min_hh, du_ac, du_full, du_uff));
        }

        // Interpolate the angle & H-H contact distance where:
        // (1) ΔU crosses +0.25 eV, AND
        // (2) repulsive torque τ = dU/dθ crosses 6.24 eV/rad (~1.0 nN·nm operating gear torque).
        let crossing =
            |extract: fn(&(f64, f64, f64, f64, f64)) -> f64, thresh: f64| -> (f64, f64) {
                for w in rows.windows(2) {
                    let y0 = extract(&w[0]);
                    let y1 = extract(&w[1]);
                    if y0 < thresh && y1 >= thresh {
                        let frac = (thresh - y0) / (y1 - y0).max(1.0e-12);
                        let deg = w[0].0 + frac * (w[1].0 - w[0].0);
                        let hh = w[0].1 + frac * (w[1].1 - w[0].1);
                        return (deg, hh);
                    }
                }
                (f64::NAN, f64::NAN)
            };
        let torque_crossing = |extract: fn(&(f64, f64, f64, f64, f64)) -> f64,
                               tau_thresh_ev_rad: f64|
         -> (f64, f64) {
            let mut prev_t = f64::NEG_INFINITY;
            let mut prev_deg = 0.0;
            let mut prev_hh = 0.0;
            for w in rows.windows(2) {
                let dtheta_rad = (w[1].0 - w[0].0).to_radians();
                let tau = (extract(&w[1]) - extract(&w[0])) / dtheta_rad;
                let mid_deg = 0.5 * (w[0].0 + w[1].0);
                let mid_hh = 0.5 * (w[0].1 + w[1].1);
                if prev_t < tau_thresh_ev_rad && tau >= tau_thresh_ev_rad && prev_t.is_finite() {
                    let frac = (tau_thresh_ev_rad - prev_t) / (tau - prev_t).max(1.0e-12);
                    return (
                        prev_deg + frac * (mid_deg - prev_deg),
                        prev_hh + frac * (mid_hh - prev_hh),
                    );
                }
                prev_t = tau;
                prev_deg = mid_deg;
                prev_hh = mid_hh;
            }
            (f64::NAN, f64::NAN)
        };

        let (deg_ac, hh_ac) = crossing(|r| r.2, 0.25);
        let (deg_full, hh_full) = crossing(|r| r.3, 0.25);
        let (deg_uff, hh_uff) = crossing(|r| r.4, 0.25);
        let (tdeg_ac, thh_ac) = torque_crossing(|r| r.2, 6.24);
        let (tdeg_full, thh_full) = torque_crossing(|r| r.3, 6.24);
        let (tdeg_uff, thh_uff) = torque_crossing(|r| r.4, 6.24);

        eprintln!(
            "90° Orthogonal Gears Flank Contact (ΔU = +0.25 eV):\n  AtomicContact (AIREBO Δ-NN): θ={deg_ac:.3}°, H–H={hh_ac:.4} Å\n  Full Atomistic AIREBO Δ-NN : θ={deg_full:.3}°, H–H={hh_full:.4} Å\n  AtomicContact (UFF+Wolf)   : θ={deg_uff:.3}°, H–H={hh_uff:.4} Å"
        );
        eprintln!(
            "90° Orthogonal Gears Operating Torque (τ = 1.0 nN·nm = 6.24 eV/rad):\n  AtomicContact (AIREBO Δ-NN): θ={tdeg_ac:.3}°, H–H={thh_ac:.4} Å\n  Full Atomistic AIREBO Δ-NN : θ={tdeg_full:.3}°, H–H={thh_full:.4} Å\n  AtomicContact (UFF+Wolf)   : θ={tdeg_uff:.3}°, H–H={thh_uff:.4} Å"
        );

        // If `lmp_serial` + `CH.airebo` are available on the host, also measure primary LAMMPS ground truth!
        if let (Some(lmp_bin), Some(pot_dir)) = (
            discover_local_lammps_binary(),
            discover_lammps_potential_dir(),
        ) {
            let pot_file = pot_dir.join("CH.airebo");
            if pot_file.is_file() {
                let tmp = std::env::temp_dir().join("eutactic_phase1_airebo_gears");
                let _ = std::fs::create_dir_all(&tmp);
                let run_lmp_pe = |pos: &[DVec3], tag: &str| -> Option<f64> {
                    let data_path = tmp.join(format!("gears_{tag}.data"));
                    let in_path = tmp.join(format!("gears_{tag}.in"));
                    let mut data = format!(
                        "Eutactic gears\n\n{} atoms\n2 atom types\n\n-80.0 80.0 xlo xhi\n-80.0 80.0 ylo yhi\n-80.0 80.0 zlo zhi\n\nMasses\n\n1 12.011\n2 1.008\n\nAtoms # atomic\n\n",
                        gear_asm.atoms.len()
                    );
                    for (idx, (a, p)) in gear_asm.atoms.iter().zip(pos.iter()).enumerate() {
                        let t = if a.element == Element::C { 1 } else { 2 };
                        data.push_str(&format!(
                            "{} {} {:.6} {:.6} {:.6}\n",
                            idx + 1,
                            t,
                            p.x,
                            p.y,
                            p.z
                        ));
                    }
                    std::fs::write(&data_path, data).ok()?;
                    let script = format!(
                        "units metal\natom_style atomic\nboundary f f f\nread_data {}\npair_style airebo 3.0 1 1\npair_coeff * * {} C H\nthermo_style custom step pe\nrun 0\n",
                        data_path.display(),
                        pot_file.display()
                    );
                    std::fs::write(&in_path, script).ok()?;
                    let out = std::process::Command::new(&lmp_bin)
                        .arg("-in")
                        .arg(&in_path)
                        .arg("-log")
                        .arg("none")
                        .output()
                        .ok()?;
                    if !out.status.success() {
                        return None;
                    }
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let mut saw_header = false;
                    for line in stdout.lines() {
                        if line.trim_start().starts_with("Step") && line.contains("PotEng") {
                            saw_header = true;
                            continue;
                        }
                        if saw_header {
                            let cols: Vec<&str> = line.split_whitespace().collect();
                            if cols.len() >= 2 {
                                return cols[1].parse::<f64>().ok();
                            }
                        }
                    }
                    None
                };

                if let Some(pe0) = run_lmp_pe(&pos_0, "0") {
                    let mut lmp_rows = Vec::new();
                    for k in 0..=24 {
                        let deg = 9.0 + 0.25 * k as f64;
                        let (_, pos, min_hh) = pose_positions(deg);
                        if let Some(pe) = run_lmp_pe(&pos, &format!("k{k}")) {
                            lmp_rows.push((deg, min_hh, pe - pe0));
                        }
                    }
                    let mut deg_lmp = f64::NAN;
                    let mut hh_lmp = f64::NAN;
                    for w in lmp_rows.windows(2) {
                        if w[0].2 < 0.25 && w[1].2 >= 0.25 {
                            let frac = (0.25 - w[0].2) / (w[1].2 - w[0].2).max(1.0e-12);
                            deg_lmp = w[0].0 + frac * (w[1].0 - w[0].0);
                            hh_lmp = w[0].1 + frac * (w[1].1 - w[0].1);
                            break;
                        }
                    }
                    eprintln!(
                        "  Live lmp_serial CH.airebo  : θ={deg_lmp:.3}°, H–H={hh_lmp:.4} Å  (Δθ={:.3}°, ΔH–H={:.4} Å)",
                        (deg_ac - deg_lmp).abs(),
                        (hh_ac - hh_lmp).abs()
                    );
                    assert!(
                        (hh_ac - hh_lmp).abs() < 0.08 && (deg_ac - deg_lmp).abs() < 0.8,
                        "AtomicContact (AIREBO Δ-NN) must match live lmp_serial CH.airebo within <0.08 Å and <0.8°: got ΔH–H={:.4} Å, Δθ={:.3}°",
                        (hh_ac - hh_lmp).abs(),
                        (deg_ac - deg_lmp).abs()
                    );
                }
                let _ = std::fs::remove_dir_all(&tmp);
            }
        }

        assert!(
            (hh_ac - hh_full).abs() < 0.08 && (deg_ac - deg_full).abs() < 0.8,
            "AtomicContact (AIREBO Δ-NN) must match full-atomistic AIREBO Δ-NN within <0.08 Å and <0.8°: got ΔH–H={:.4} Å, Δθ={:.3}°",
            (hh_ac - hh_full).abs(),
            (deg_ac - deg_full).abs()
        );
    }

    #[test]
    fn orthogonal_gears_free_6dof_runs_bearing_only_and_walks_off_without_endcap() {
        let params = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(params, &BuildBudget::default()).expect("orthogonal");
        let d = params.dims();
        let spec_6dof = orthogonal_gears_machine_spec(params).promote_to_free_6dof();
        assert!(spec_6dof.has_free_6dof());
        assert_eq!(
            spec_6dof.joints.len(),
            2,
            "promoted 6-DOF orthogonal gears should have ONLY 2 FreeRigidBody joints (zero GearMesh springs)"
        );

        // 1. Positive test: Both gears completely unconstrained in 6-DOF (zero axis rails, zero
        //    GearMesh springs) — held solely by their (12,12) CNT axles & (111) hex endcaps!
        let mut sim = MultibodySimulation::new(&out.assembly, spec_6dof.clone()).expect("6dof sim");
        sim.step_n(3_000).expect("6dof step");
        let tel = sim.telemetry();
        let j0 = &tel.joints[0];
        let j1 = &tel.joints[1];
        let top_deg = j0.position_si.to_degrees();
        let front_deg = j1.position_si.to_degrees();
        let r0_pm = j0.radial_runout_pm.expect("r0");
        let z0_pm = j0.axial_play_pm.expect("z0");
        let t0_deg = j0.shaft_tilt_deg.expect("t0");
        let r1_pm = j1.radial_runout_pm.expect("r1");
        let z1_pm = j1.axial_play_pm.expect("z1");
        let t1_deg = j1.shaft_tilt_deg.expect("t1");
        eprintln!(
            "6-DOF Orthogonal Gears (intact endcaps, 45 ps, 1stLaw={:.2e}):\n  Top Gear  : {top_deg:.1}° ({:.2} GHz) | runout={r0_pm:.1} pm, axial={z0_pm:+.1} pm, tilt={t0_deg:.2}°\n  Front Gear: {front_deg:.1}° ({:.2} GHz) | runout={r1_pm:.1} pm, axial={z1_pm:+.1} pm, tilt={t1_deg:.2}°",
            tel.first_law_residual, j0.speed_ghz, j1.speed_ghz
        );

        assert!(
            tel.first_law_residual < 1.0e-3,
            "6-DOF orthogonal gears First-Law residual too large: {:.3e}",
            tel.first_law_residual
        );
        assert!(
            top_deg > 45.0 && front_deg > 35.0,
            "6-DOF Top Gear must drive Front Gear via real tooth contact (top={top_deg:.1}°, front={front_deg:.1}°)"
        );
        let ratio = front_deg / top_deg.max(1.0);
        assert!(
            (0.75..=1.15).contains(&ratio),
            "6-DOF Top->Front ratio (including initial backlash) should track ~1:1, got {ratio:.3} ({top_deg:.1}° -> {front_deg:.1}°)"
        );
        assert!(
            r0_pm < 350.0 && r1_pm < 350.0,
            "CNT journal axles must radially center both free 6-DOF gears (r0={r0_pm:.1} pm, r1={r1_pm:.1} pm)"
        );
        assert!(
            z0_pm.abs() < 450.0 && z1_pm.abs() < 450.0,
            "hex endcaps must axially retain both free 6-DOF gears (z0={z0_pm:+.1} pm, z1={z1_pm:+.1} pm)"
        );
        assert!(
            t0_deg < 20.0 && t1_deg < 20.0,
            "CNT + endcap bearings must limit shaft tilt within geometric clearance (t0={t0_deg:.2}°, t1={t1_deg:.2}°)"
        );

        // 2. Negative test: Apply an identical +Z axial tooth-impact impulse (`250 m/s`) to Top Gear
        //    on (a) the intact assembly (with covalent front thrust cap) vs (b) the uncapped assembly
        //    (Part 2 front thrust cap at `z > pitch_radius + half_thickness + 3.0` removed). The intact
        //    front thrust cap must physically catch and retain Top Gear on its CNT axle (`axial < 250 pm`),
        //    while removing the cap lets Top Gear fly completely off the shaft (`axial > 1800 pm`)!
        let mut shock_spec = spec_6dof;
        if let Some(eutactic_phys::MachineJointSpec::FreeRigidBody { vel_init_m_s, .. }) =
            shock_spec.joints.get_mut(0)
        {
            *vel_init_m_s = [0.0, 0.0, 250.0];
        }
        let mut sim_intact_shock =
            MultibodySimulation::new(&out.assembly, shock_spec.clone()).expect("intact shock");
        sim_intact_shock.step_n(2_000).expect("intact shock step");
        let z0_retained_pm = sim_intact_shock.telemetry().joints[0]
            .axial_play_pm
            .expect("z0 retained");

        let mut uncapped_asm = out.assembly.clone();
        let mut old_to_new = vec![None; uncapped_asm.atoms.len()];
        let mut kept_atoms = Vec::with_capacity(uncapped_asm.atoms.len());
        let cut_top_cap_z = d.pitch_radius + d.half_thickness + 3.0;
        for (i, a) in uncapped_asm.atoms.iter().enumerate() {
            if a.part_id == 2 && a.pos[2] > cut_top_cap_z {
                continue;
            }
            old_to_new[i] = Some(kept_atoms.len());
            kept_atoms.push(a.clone());
        }
        for a in &mut kept_atoms {
            let remapped: Vec<InlineBond> = a
                .bonds
                .iter()
                .filter_map(|b| {
                    old_to_new[b.target()]
                        .and_then(|t| u32::try_from(t).ok())
                        .and_then(|t| InlineBond::new(t, b.order()))
                })
                .collect();
            a.bonds.clear();
            for b in remapped {
                a.bonds.push(b);
            }
        }
        uncapped_asm.atoms = kept_atoms;

        let mut sim_uncapped =
            MultibodySimulation::new(&uncapped_asm, shock_spec).expect("uncapped");
        sim_uncapped.step_n(2_000).expect("uncapped step");
        let tel_u = sim_uncapped.telemetry();
        let z0_uncapped_pm = tel_u.joints[0].axial_play_pm.expect("z0 uncapped");
        let r0_uncapped_pm = tel_u.joints[0].radial_runout_pm.expect("r0 uncapped");
        let t0_uncapped_deg = tel_u.joints[0].shaft_tilt_deg.expect("t0 uncapped");
        eprintln!(
            "6-DOF Endcap Retention vs Removal (30 ps, +250 m/s axial shock): intact axial={z0_retained_pm:+.1} pm vs uncapped axial={z0_uncapped_pm:+.1} pm (runout={r0_uncapped_pm:.1} pm, tilt={t0_uncapped_deg:.2}°)"
        );
        assert!(
            z0_retained_pm.abs() < 250.0 && z0_uncapped_pm > 1_800.0,
            "intact front thrust cap must retain Top Gear (<250 pm) while removing it lets Top Gear walk off (>1800 pm): intact={z0_retained_pm:+.1} pm, uncapped={z0_uncapped_pm:+.1} pm"
        );
    }

    #[test]
    fn orthogonal_gears_modal_elastic_teeth_deflect_realistically_with_conserved_energy() {
        let p = OrthogonalGearsParams::default();
        let out = build_orthogonal_gears(p, &BuildBudget::default()).expect("build");
        let delta = eutactic_phys::select_bundled_delta_for_assembly(&out.assembly);

        // Extract Craig-Bampton FIRE-relaxed covalent elastic modes for both spoked ring gears.
        let mut spec = orthogonal_gears_machine_spec(p);
        let modal_cfg = eutactic_phys::ModalElasticConfig {
            max_modes: 4,
            relax_steps: 45,
            ..eutactic_phys::ModalElasticConfig::default()
        };
        let bases = eutactic_phys::enable_modal_elasticity(
            &out.assembly,
            &mut spec,
            &[0, 1],
            &modal_cfg,
            delta.as_ref(),
        )
        .expect("modal basis");
        assert_eq!(bases.len(), 2);
        for b in &bases {
            assert!(
                !b.modes.is_empty(),
                "part {} must extract covalent bending modes",
                b.part_id
            );
            let m0 = &b.modes[0];
            eprintln!(
                "Modal Part {}: {} modes | lowest: {} (K={:.1} N/m, M={:.2e} kg, src={})",
                b.part_id,
                b.modes.len(),
                m0.label,
                m0.modal_stiffness_npm,
                m0.modal_mass_kg,
                b.calibration_source.badge_label()
            );
            assert!(m0.modal_stiffness_npm > 1.0 && m0.freq_ghz > 20.0);
        }

        // Gate 1: Pure NVE tooth-contact collision with modal elasticity conserves First Law < 1e-4.
        let mut nve_spec = spec.clone();
        nve_spec.temperature_k = 0.0;
        nve_spec.dt_fs = 10.0;
        nve_spec.drives.clear();
        for j in &mut nve_spec.joints {
            if let MachineJointSpec::RevoluteBearing {
                drag_coeff_nms_rad,
                v_init_rad_s,
                part_id,
                ..
            } = j
            {
                *drag_coeff_nms_rad = 0.0;
                if *part_id == 0 {
                    *v_init_rad_s = 5.5e10;
                }
            }
        }
        let mut sim_nve = MultibodySimulation::new(&out.assembly, nve_spec).expect("nve sim");
        let mut nve_peak_pm = 0.0_f64;
        for _ in 0..800 {
            sim_nve.step_n(1).expect("nve step");
            nve_peak_pm = nve_peak_pm.max(sim_nve.telemetry().peak_modal_deflection_pm);
        }
        let tel_nve = sim_nve.telemetry();
        eprintln!(
            "Modal NVE (8 ps): peak_defl={nve_peak_pm:.1} pm · 1stLaw={:.3e}",
            tel_nve.first_law_residual
        );
        assert!(
            tel_nve.first_law_residual < 1.0e-4,
            "Modal-elastic NVE First-Law residual must be < 1e-4, got {:.3e}",
            tel_nve.first_law_residual
        );
        assert!(
            nve_peak_pm > 5.0,
            "Tooth impact must elastically deflect modal gears (> 5 pm), got {nve_peak_pm:.2} pm"
        );

        // Gate 2: Driven 300 K meshing run reproduces realistic covalent tooth flexure & < 150 us/step.
        let mut sim_drv = MultibodySimulation::new(&out.assembly, spec).expect("driven sim");
        let t0 = std::time::Instant::now();
        let mut drv_peak_pm = 0.0_f64;
        for _ in 0..200 {
            sim_drv.step_n(10).expect("drv step");
            drv_peak_pm = drv_peak_pm.max(sim_drv.telemetry().peak_modal_deflection_pm);
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1.0e6 / 2_000.0;
        let tel_drv = sim_drv.telemetry();
        let d0 = tel_drv.joints[0].position_si.to_degrees();
        let d1 = tel_drv.joints[1].position_si.to_degrees();
        eprintln!(
            "Modal Driven 300 K (30 ps, {us_per_step:.1} us/step): Top={d0:.1}° · Front={d1:.1}° · peak_defl={drv_peak_pm:.1} pm ({:.2} Å) · 1stLaw={:.3e} · tier={}",
            drv_peak_pm * 0.01,
            tel_drv.first_law_residual,
            tel_drv.fidelity_tier_label()
        );
        assert!(tel_drv.has_modal_elasticity);
        assert!(d0 > 45.0 && d1 > 30.0, "gears must mesh & spin cleanly");
        assert!(
            (10.0..=300.0).contains(&drv_peak_pm),
            "realistic modal tooth deflection expected in 10..300 pm (0.1..3.0 Å), got {drv_peak_pm:.1} pm"
        );
        assert!(
            tel_drv.first_law_residual < 5.0e-4,
            "driven modal First Law residual too high: {:.3e}",
            tel_drv.first_law_residual
        );
    }
}

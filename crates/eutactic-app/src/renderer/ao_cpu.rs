//! CPU cavity ambient-occlusion, bulk-interior occlusion culling, and perceptual color ramps.

use eutactic_core::{Assembly, Element, SpatialHash};
use glam::DVec3;

use super::RenderStyle;

/// Okabe-Ito-inspired colorblind-safe categorical palette for Subassembly lens parts
/// (eliminates deuteranopia/protanopia green-vs-rose collapse under 3D shading).
pub(super) fn part_palette(part_id: u16) -> [f32; 3] {
    match part_id % 6 {
        0 => [0.34, 0.68, 0.90], // sky blue
        1 => [0.90, 0.62, 0.08], // golden orange
        2 => [0.08, 0.62, 0.48], // bluish teal
        3 => [0.84, 0.37, 0.08], // vermilion
        4 => [0.76, 0.50, 0.72], // reddish purple
        _ => [0.88, 0.84, 0.34], // warm yellow
    }
}

/// Returns the exact world-space rendered sphere radius (`Å`) of `elem` under `style`.
#[inline]
pub(super) fn rendered_atom_radius(elem: Element, style: RenderStyle) -> f32 {
    match style {
        RenderStyle::SpaceFilling => elem.vdw_radius_angstrom() as f32,
        RenderStyle::BallAndStick => elem.display_radius_angstrom(),
        RenderStyle::CovalentLattice => 0.21,
    }
}

/// Conservative radial shrink applied to neighbor vdW radii when checking whether an atom's
/// Space-Filling surface sphere is hermetically enclosed. Using `0.90` on a 64-direction Fibonacci
/// sphere preserves 100% culling of bulk cubic-diamond interiors while preventing tiny pinhole or
/// curved-surface false positives on hollow bores and strained heteroatomic shells.
const BULK_SEAL_RADIUS_SCALE: f64 = 0.90;

/// Maximum center-to-center distance at which two heavy atoms in `eutactic`'s 12-element palette
/// (`max r_vdW = 2.11 Å` for Ge) can overlap under [`BULK_SEAL_RADIUS_SCALE`]:
/// `2.11 + 0.90 * 2.11 = 4.009 Å`.
const BULK_SEAL_SEARCH_RADIUS: f64 = 4.05;

/// 64 near-uniform unit directions on `S²` (golden-angle Fibonacci lattice) used for rotation-
/// invariant solid-angle sphere-covering checks in Space-Filling interior culling.
pub(super) const SPHERE_COVER_DIRS_64: [[f64; 3]; 64] = [
    [0.176_084_807_337, 0.000_000_000_000, 0.984_375_000_000],
    [-0.223_110_733_188, 0.204_387_707_828, 0.953_125_000_000],
    [0.033_876_366_675, -0.386_003_725_573, 0.921_875_000_000],
    [0.276_680_578_992, 0.360_880_820_470, 0.890_625_000_000],
    [-0.503_529_184_064, -0.089_067_222_762, 0.859_375_000_000],
    [0.472_961_522_753, -0.300_859_406_318, 0.828_125_000_000],
    [-0.156_838_439_394, 0.583_431_177_007, 0.796_875_000_000],
    [-0.296_495_567_066, -0.570_884_172_214, 0.765_625_000_000],
    [0.637_558_653_707, 0.232_835_397_777, 0.734_375_000_000],
    [-0.657_270_942_922, 0.271_311_890_571, 0.703_125_000_000],
    [0.313_927_705_695, -0.670_845_272_751, 0.671_875_000_000],
    [0.229_806_282_059, 0.732_658_639_546, 0.640_625_000_000],
    [-0.686_010_527_241, -0.397_557_122_800, 0.609_375_000_000],
    [0.796_916_851_021, -0.175_199_934_170, 0.578_125_000_000],
    [-0.481_506_565_339, 0.684_893_540_567, 0.546_875_000_000],
    [-0.110_109_805_324, -0.849_709_768_184, 0.515_625_000_000],
    [0.668_961_187_156, 0.563_801_196_747, 0.484_375_000_000],
    [-0.890_685_741_516, 0.036_832_651_760, 0.453_125_000_000],
    [0.642_663_027_181, -0.639_535_548_558, 0.421_875_000_000],
    [-0.042_521_530_715, 0.919_567_305_204, 0.390_625_000_000],
    [-0.597_905_438_147, -0.716_490_541_745, 0.359_375_000_000],
    [0.936_198_173_349, 0.125_964_140_109, 0.328_125_000_000],
    [-0.783_851_046_520, 0.545_383_141_694, 0.296_875_000_000],
    [0.211_596_814_515, -0.940_569_055_127, 0.265_625_000_000],
    [0.483_332_530_326, 0.843_479_711_969, 0.234_375_000_000],
    [-0.932_831_814_259, -0.297_598_791_466, 0.203_125_000_000],
    [0.894_282_081_878, -0.413_181_004_412, 0.171_875_000_000],
    [-0.382_224_766_989, 0.913_306_540_475, 0.140_625_000_000],
    [-0.336_421_754_666, -0.935_338_180_747, 0.109_375_000_000],
    [0.882_483_919_010, 0.463_808_815_207, 0.078_125_000_000],
    [-0.965_907_076_033, 0.254_610_005_390, 0.046_875_000_000],
    [0.540_771_714_096, -0.841_024_263_983, 0.015_625_000_000],
    [0.169_355_495_439, 0.985_431_162_253, -0.015_625_000_000],
    [-0.789_754_092_717, -0.611_629_959_544, -0.046_875_000_000],
    [0.993_539_681_428, -0.082_312_731_713, -0.078_125_000_000],
    [-0.675_005_249_324, 0.729_660_895_731, -0.109_375_000_000],
    [0.004_829_801_392, -0.990_051_151_403, -0.140_625_000_000],
    [0.661_886_686_971, 0.729_633_468_247, -0.171_875_000_000],
    [-0.974_974_476_443, -0.090_360_415_336, -0.203_125_000_000],
    [0.774_372_285_660, -0.587_720_956_388, -0.234_375_000_000],
    [-0.172_553_853_517, 0.948_508_580_357, -0.265_625_000_000],
    [-0.508_593_789_485, -0.808_206_404_127, -0.296_875_000_000],
    [0.911_040_435_213, 0.249_678_412_726, -0.328_125_000_000],
    [-0.830_249_236_006, 0.426_070_200_185, -0.359_375_000_000],
    [0.319_998_626_021, -0.863_141_349_212, -0.390_625_000_000],
    [0.341_847_232_736, 0.839_739_217_761, -0.421_875_000_000],
    [-0.805_561_293_001, -0.381_770_530_023, -0.453_125_000_000],
    [0.836_027_834_778, -0.257_756_316_802, -0.484_375_000_000],
    [-0.433_224_498_122, 0.739_220_801_657, -0.515_625_000_000],
    [-0.175_775_127_781, -0.818_554_114_783, -0.546_875_000_000],
    [0.665_199_377_084, 0.472_526_478_732, -0.578_125_000_000],
    [-0.786_795_382_971, 0.098_056_793_294, -0.609_375_000_000],
    [0.497_699_465_479, -0.584_717_753_653, -0.640_625_000_000],
    [0.026_992_203_715, 0.740_172_551_040, -0.671_875_000_000],
    [-0.499_107_140_507, -0.506_465_494_056, -0.703_125_000_000],
    [0.677_858_457_374, 0.034_659_358_644, -0.734_375_000_000],
    [-0.495_910_135_287, 0.409_745_649_269, -0.765_625_000_000],
    [0.083_480_715_726, -0.598_348_731_491, -0.796_875_000_000],
    [0.317_895_795_300, 0.461_683_059_799, -0.828_125_000_000],
    [-0.498_324_146_491, -0.114_663_221_649, -0.859_375_000_000],
    [0.395_650_686_321, -0.224_159_862_127, -0.890_625_000_000],
    [-0.119_570_421_116, 0.368_577_534_271, -0.921_875_000_000],
    [-0.125_566_078_254, -0.275_292_379_784, -0.953_125_000_000],
    [0.162_099_963_566, 0.068_771_078_129, -0.984_375_000_000],
];

/// Marks all sample directions on atom `i`'s vdW sphere `B(p_i, r_i)` whose surface points
/// `p_i + r_i * u_k` lie inside neighbor `j`'s conservatively scaled vdW sphere
/// `B(p_j, BULK_SEAL_RADIUS_SCALE * r_j)`:
/// `||r_i * u_k - d||^2 <= r_j_eff^2  <=>  d · u_k >= (r_i^2 + d^2 - r_j_eff^2) / (2 * r_i)`.
#[inline]
fn update_sphere_cover_mask(
    mut covered: u64,
    d: DVec3,
    d2: f64,
    ri: f64,
    ri2: f64,
    inv_2ri: f64,
    rj_raw: f64,
) -> u64 {
    let rj = rj_raw * BULK_SEAL_RADIUS_SCALE;
    let sum_r = ri + rj;
    if d2 >= sum_r * sum_r {
        return covered;
    }
    let thresh = (ri2 + d2 - rj * rj) * inv_2ri;
    let mut rem = !covered;
    while rem != 0 {
        let k = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if let Some(&[ux, uy, uz]) = SPHERE_COVER_DIRS_64.get(k)
            && d.x * ux + d.y * uy + d.z * uz >= thresh
        {
            covered |= 1u64 << k;
        }
    }
    covered
}

/// Fast `4.05 Å`-radius bulk-interior seal check used when Live GPU Neural Cavity AO (or Off) is
/// active (avoids the `5.6 Å` CPU AO neighbor loop on edits while preserving bit-for-bit identical
/// `Space-Filling` interior atom culling with [`compute_baked_cavity_ao_and_interior`]).
pub(super) fn compute_bulk_interior_only(
    assembly: &Assembly,
    positions: &[DVec3],
    visible_parts: &[bool],
    hide_h: bool,
) -> Vec<bool> {
    let n = assembly.atoms.len().min(positions.len());
    if n == 0 || n > 150_000 {
        return vec![false; n];
    }
    let search_r = BULK_SEAL_SEARCH_RADIUS;
    let mut grid = SpatialHash::with_capacity(search_r, n / 4 + 1);
    for (idx, (&p, atom)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && atom.element == Element::H);
        if vis && atom.element != Element::H {
            grid.insert(idx, p);
        }
    }
    let mut bulk_interior = vec![false; n];
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        if ai.element == Element::H {
            continue;
        }
        let vis = visible_parts
            .get(usize::from(ai.part_id))
            .copied()
            .unwrap_or(true);
        if !vis {
            continue;
        }
        let ri = ai.element.vdw_radius_angstrom();
        let ri2 = ri * ri;
        let inv_2ri = 0.5 / ri;
        let mut close_heavy: u8 = 0;
        let mut covered: u64 = 0;
        grid.for_each_in_radius(pi, search_r, |j| {
            if j == i {
                return;
            }
            let (Some(&pj), Some(aj)) = (positions.get(j), assembly.atoms.get(j)) else {
                return;
            };
            if aj.part_id != ai.part_id {
                return;
            }
            let d = pj - pi;
            let d2 = d.length_squared();
            if d2 < 0.25 {
                return;
            }
            if d2 <= 2.25 * 2.25 {
                close_heavy = close_heavy.saturating_add(1);
            }
            if covered != u64::MAX {
                covered = update_sphere_cover_mask(
                    covered,
                    d,
                    d2,
                    ri,
                    ri2,
                    inv_2ri,
                    aj.element.vdw_radius_angstrom(),
                );
            }
        });
        if close_heavy >= 4
            && covered == u64::MAX
            && let Some(slot) = bulk_interior.get_mut(i)
        {
            *slot = true;
        }
    }
    bulk_interior
}

/// Computes fast spatial-hash baked per-atom cavity Ambient Occlusion (`[0.24, 1.0]`)
/// alongside exact solid-angle bulk-interior occlusion flags for `Space-Filling (vdW)` culling.
///
/// An atom is marked `bulk_interior` only when it is a heavy atom (`element != H`) with
/// `>= 4` same-part heavy first-shell neighbors (`<= 2.25 Å`) and all 64 Fibonacci directions on
/// its vdW sphere strictly enclosed by conservatively scaled (`0.90×`) same-part heavy neighbor
/// vdW spheres. Such atoms are hermetically enclosed inside solid vdW shells from every view
/// angle unless revealed by a cutaway plane or non-Space-Filling mode.
pub(super) fn compute_baked_cavity_ao_and_interior(
    assembly: &Assembly,
    positions: &[DVec3],
    visible_parts: &[bool],
    hide_h: bool,
) -> (Vec<f32>, Vec<bool>) {
    let n = assembly.atoms.len().min(positions.len());
    if n == 0 || n > 150_000 {
        return (vec![1.0; n], vec![false; n]);
    }
    let ao_radius = 5.6_f64;
    let ao_r2 = ao_radius * ao_radius;
    let mut grid = SpatialHash::with_capacity(ao_radius, n / 4 + 1);
    for (idx, (&p, atom)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(atom.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && atom.element == Element::H);
        if vis {
            grid.insert(idx, p);
        }
    }

    let mut ao = vec![1.0_f32; n];
    let mut bulk_interior = vec![false; n];
    for (i, (&pi, ai)) in positions.iter().zip(assembly.atoms.iter()).enumerate() {
        let vis = visible_parts
            .get(usize::from(ai.part_id))
            .copied()
            .unwrap_or(true)
            && !(hide_h && ai.element == Element::H);
        if !vis {
            continue;
        }
        let ri = ai.element.vdw_radius_angstrom();
        let ri2 = ri * ri;
        let inv_2ri = 0.5 / ri;
        let is_heavy_i = ai.element != Element::H;
        let mut occ_sum = 0.0_f64;
        let mut occ_vec = DVec3::ZERO;
        let mut close_heavy: u8 = 0;
        let mut covered: u64 = 0;
        grid.for_each_in_radius(pi, ao_radius, |j| {
            if j == i {
                return;
            }
            let (Some(&pj), Some(aj)) = (positions.get(j), assembly.atoms.get(j)) else {
                return;
            };
            let d = pj - pi;
            let d2 = d.length_squared();
            if d2 < 0.25 || d2 > ao_r2 {
                return;
            }
            let dist = d2.sqrt();
            let rj = aj.element.vdw_radius_angstrom();
            let falloff = (1.0 - dist / ao_radius).max(0.0);
            let w = (rj * rj * falloff) / (d2 + 1.4);
            occ_sum += w;
            occ_vec += (d / dist) * w;

            if is_heavy_i && aj.element != Element::H && aj.part_id == ai.part_id {
                if d2 <= 2.25 * 2.25 {
                    close_heavy = close_heavy.saturating_add(1);
                }
                if covered != u64::MAX {
                    covered = update_sphere_cover_mask(covered, d, d2, ri, ri2, inv_2ri, rj);
                }
            }
        });
        // Cavity occlusion = isotropic density minus exposed-surface bias.
        let cavity = (occ_sum - 0.58 * occ_vec.length()).max(0.0);
        let val = (1.0 / (1.0 + 0.16 * cavity)).clamp(0.24, 1.0) as f32;
        if let Some(slot) = ao.get_mut(i) {
            *slot = val;
        }
        if is_heavy_i
            && close_heavy >= 4
            && covered == u64::MAX
            && let Some(slot) = bulk_interior.get_mut(i)
        {
            *slot = true;
        }
    }
    (ao, bulk_interior)
}

pub(super) fn clearance_color(dist_angstrom: f32, semantic: [[f32; 3]; 3]) -> [f32; 3] {
    let [success, warning, error] = semantic;
    if !dist_angstrom.is_finite() || dist_angstrom > 5.0 {
        [0.42, 0.44, 0.48]
    } else if dist_angstrom < 2.4 {
        error
    } else if dist_angstrom < 3.1 {
        warning
    } else if dist_angstrom <= 4.1 {
        success
    } else {
        [0.34, 0.54, 0.78]
    }
}

/// Diverging electrostatic surface-charge ramp: `δ−` (`-0.50 e`, crimson-coral) ↔ neutral
/// (`0.00 e`, light slate) ↔ `δ+` (`+0.50 e`, cobalt blue).
pub(super) fn surface_charge_color(q_e: f32) -> [f32; 3] {
    if !q_e.is_finite() {
        return [0.76, 0.79, 0.84];
    }
    let neutral = [0.76_f32, 0.79, 0.84];
    let t = (q_e.abs() / 0.50).clamp(0.0, 1.0).powf(0.75);
    let end = if q_e < 0.0 {
        [0.92_f32, 0.24, 0.22]
    } else {
        [0.20_f32, 0.48, 0.96]
    };
    [
        neutral[0] + (end[0] - neutral[0]) * t,
        neutral[1] + (end[1] - neutral[1]) * t,
        neutral[2] + (end[2] - neutral[2]) * t,
    ]
}

/// Unified Lattice 4-stop Cryo-to-Thermal perceptual ramp (`#2C3B4E → #2B9EB3 → #EAB348 → #F25C54`).
pub(super) fn heat_ramp(t: f32) -> [f32; 3] {
    crate::theme::LatticeViewportPalette::heat_ramp(t)
}

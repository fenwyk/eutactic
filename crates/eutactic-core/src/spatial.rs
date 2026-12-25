//! Deterministic 3D spatial hash grid for `O(1)` radius queries.

use glam::DVec3;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Uniform 3D spatial hash supporting fast, deterministic neighborhood queries.
#[derive(Debug, Clone)]
pub struct SpatialHash {
    inv_cell_size: f64,
    cells: FxHashMap<(i32, i32, i32), SmallVec<[usize; 8]>>,
}

impl SpatialHash {
    /// Creates an empty spatial hash with the given cell edge length in Ångströms.
    #[must_use]
    pub fn new(cell_size: f64) -> Self {
        let safe_size = if cell_size > 1e-6 { cell_size } else { 1.0 };
        Self {
            inv_cell_size: 1.0 / safe_size,
            cells: FxHashMap::default(),
        }
    }

    /// Pre-allocates bucket capacity for `expected_cells` occupied cells.
    #[must_use]
    pub fn with_capacity(cell_size: f64, expected_cells: usize) -> Self {
        let safe_size = if cell_size > 1e-6 { cell_size } else { 1.0 };
        Self {
            inv_cell_size: 1.0 / safe_size,
            cells: FxHashMap::with_capacity_and_hasher(expected_cells, Default::default()),
        }
    }

    /// Computes integer cell coordinates for a point.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    fn cell_coords(&self, p: DVec3) -> (i32, i32, i32) {
        (
            (p.x * self.inv_cell_size).floor() as i32,
            (p.y * self.inv_cell_size).floor() as i32,
            (p.z * self.inv_cell_size).floor() as i32,
        )
    }

    /// Inserts an item index located at `pos`.
    pub fn insert(&mut self, index: usize, pos: DVec3) {
        let key = self.cell_coords(pos);
        self.cells.entry(key).or_default().push(index);
    }

    /// Visits every candidate index inside cells overlapping the `radius` sphere around `pos`.
    ///
    /// Cells are traversed in deterministic `(x, y, z)` lexicographic order.
    #[allow(clippy::cast_possible_truncation)]
    pub fn for_each_in_radius<F>(&self, pos: DVec3, radius: f64, mut f: F)
    where
        F: FnMut(usize),
    {
        let r = radius.max(0.0);
        let min_c = self.cell_coords(pos - DVec3::splat(r));
        let max_c = self.cell_coords(pos + DVec3::splat(r));

        for cx in min_c.0..=max_c.0 {
            for cy in min_c.1..=max_c.1 {
                for cz in min_c.2..=max_c.2 {
                    if let Some(bucket) = self.cells.get(&(cx, cy, cz)) {
                        for &idx in bucket {
                            f(idx);
                        }
                    }
                }
            }
        }
    }
}

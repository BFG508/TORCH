//! Balanced dyadic leaf meshes with one flux per matching subface.

use crate::config::{Boundary, Config};
use crate::error::{Result, invalid};
use crate::geometry::{Corner, area, indices, volume};
use std::ops::Range;

/// Refinement level followed by the cell index on that level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub level: u32,
    pub index: [i64; 3],
}

impl Key {
    /// Canonical order: level, then z, y, x with x fastest.
    fn rank(&self) -> (u32, i64, i64, i64) {
        (self.level, self.index[2], self.index[1], self.index[0])
    }

    pub fn parent(&self) -> Key {
        Key { level: self.level - 1, index: self.index.map(|i| i / 2) }
    }

    pub fn child(&self, offset: &[i64; 3]) -> Key {
        let index = std::array::from_fn(|k| 2 * self.index[k] + offset[k]);
        Key { level: self.level + 1, index }
    }
}

/// Child index offsets of a refined leaf, first axis fastest.
pub fn child_offsets(dimension: usize) -> Vec<[i64; 3]> {
    indices(&[2, 2, 2][..dimension]).iter().map(|o| o.map(|v| v as i64)).collect()
}

/// Marks the missing leaf of a boundary face.
pub const OUTSIDE: usize = usize::MAX;

#[derive(Clone)]
pub struct Face {
    /// Adjacent leaves, or [`OUTSIDE`].
    pub left: usize,
    pub right: usize,
    pub area: f64,
    /// Vectors from the leaf centers to the face center.
    pub offset: [Corner; 2],
    /// Distance between the two centers.
    pub displacement: Corner,
}

impl Face {
    /// The side whose leaf is outside the domain, if any.
    pub fn outside(&self) -> Option<bool> {
        match (self.left == OUTSIDE, self.right == OUTSIDE) {
            (true, _) => Some(false),
            (_, true) => Some(true),
            _ => None,
        }
    }

    pub fn inner(&self) -> usize {
        if self.left == OUTSIDE { self.right } else { self.left }
    }
}

/// Face number and whether the leaf is on its right side.
pub type Incidence = (usize, bool);

/// A forest of binary, quad or octrees covering the domain.
#[derive(Clone)]
pub struct LeafMesh {
    pub dimension: usize,
    pub keys: Vec<Key>,
    pub low: Vec<Corner>,
    pub high: Vec<Corner>,
    pub volumes: Vec<f64>,
    pub divergence: Vec<Corner>,
    pub faces: Vec<Face>,
    /// Faces of each direction.
    pub ranges: Vec<Range<usize>>,
    pairs: Vec<Incidence>,
    starts: Vec<usize>,
    /// Inverse least-squares matrix of every leaf.
    pub inverse: Vec<[Corner; 3]>,
}

fn add(a: &Corner, b: &Corner, scale: f64) -> Corner {
    std::array::from_fn(|k| a[k] + scale * b[k])
}

pub fn dot(a: &Corner, b: &Corner) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl LeafMesh {
    /// The root grid of a configuration.
    pub fn root(c: &Config) -> Result<Self> {
        let amr = c.amr.as_ref().expect("adaptive configuration");
        if (c.cells() as u128) << (c.dimension as u32 * amr.min_level) > amr.max_cells as u128 {
            return invalid("AMR capacity cannot cover the minimum level");
        }
        let key = |i: &[usize; 3]| Key { level: 0, index: i.map(|v| v as i64) };
        Self::new(c, indices(&c.counts_xyz).iter().map(key).collect())
    }

    pub fn new(c: &Config, mut keys: Vec<Key>) -> Result<Self> {
        let d = c.dimension;
        let amr = c.amr.as_ref().expect("adaptive configuration");
        if keys.is_empty() || keys.len() > amr.max_cells {
            return invalid("Invalid adaptive leaf keys/count");
        }
        keys.sort_unstable_by_key(Key::rank);
        let count = |k: usize, level: u32| (c.counts_xyz[k] as i64) << level;
        for key in &keys {
            if key.level > amr.max_level {
                return invalid("Leaf level is outside configured bounds");
            }
            if (0..3).any(|k| key.index[k] < 0 || key.index[k] >= if k < d { count(k, key.level) } else { 1 })
            {
                return invalid("Leaf indices are outside the domain");
            }
        }
        let mut mesh = Self {
            dimension: d,
            low: vec![],
            high: vec![],
            volumes: vec![],
            divergence: vec![],
            faces: vec![],
            ranges: vec![],
            pairs: vec![],
            starts: vec![],
            inverse: vec![],
            keys,
        };
        mesh.validate_cover(c, amr.max_level)?;
        let unit: Corner =
            std::array::from_fn(
                |k| if k < d { c.lengths_xyz[k] / count(k, amr.max_level) as f64 } else { 0.0 },
            );
        let origin: Corner = std::array::from_fn(|k| if k < d { c.origins_xyz[k] } else { 0.0 });
        let position =
            |fine: &[i64; 3]| -> Corner { std::array::from_fn(|k| origin[k] + fine[k] as f64 * unit[k]) };
        let fine = |key: &Key, shift: i64| key.index.map(|i| (i + shift) << (amr.max_level - key.level));
        for key in &mesh.keys {
            let (low, high) = (position(&fine(key, 0)), position(&fine(key, 1)));
            let v = volume(c, &low, &high);
            if !(v.is_finite() && v > 0.0) {
                return invalid("Nonpositive adaptive volumes");
            }
            let mut divergence = [0.0; 3];
            for (k, out) in divergence.iter_mut().enumerate().take(d) {
                *out = (area(c, k, high[k], &low, &high) - area(c, k, low[k], &low, &high)) / v;
            }
            mesh.low.push(low);
            mesh.high.push(high);
            mesh.volumes.push(v);
            mesh.divergence.push(divergence);
        }
        mesh.connect(c, amr.max_level, &position)?;
        mesh.pair_leaves();
        Ok(mesh)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn center(&self, leaf: usize) -> Corner {
        std::array::from_fn(|k| 0.5 * (self.low[leaf][k] + self.high[leaf][k]))
    }

    pub fn width(&self, leaf: usize) -> Corner {
        std::array::from_fn(|k| self.high[leaf][k] - self.low[leaf][k])
    }

    /// Number of the leaf with this key.
    pub fn find(&self, key: &Key) -> Option<usize> {
        self.keys.binary_search_by_key(&key.rank(), Key::rank).ok()
    }

    /// Faces of one leaf.
    pub fn faces_of(&self, leaf: usize) -> &[Incidence] {
        &self.pairs[self.starts[leaf]..self.starts[leaf + 1]]
    }

    fn validate_cover(&self, c: &Config, max_level: u32) -> Result<()> {
        if self.keys.windows(2).any(|k| k[0] == k[1]) {
            return invalid("Duplicate leaf keys");
        }
        // Exact integer volumes in units of the finest cells.
        let mut covered = vec![0u64; c.cells()];
        for key in &self.keys {
            let mut up = *key;
            while up.level > 0 {
                up = up.parent();
                if self.find(&up).is_some() {
                    return invalid("Overlapping adaptive cells");
                }
            }
            let n = |k: usize| c.counts_xyz.get(k).copied().unwrap_or(1);
            let [x, y, z] = up.index.map(|i| i as usize);
            covered[x + n(0) * (y + n(1) * z)] += 1 << (self.dimension as u32 * (max_level - key.level));
        }
        if covered.iter().any(|&v| v != 1 << (self.dimension as u32 * max_level)) {
            return invalid("Adaptive leaves leave domain holes");
        }
        Ok(())
    }

    fn connect(&mut self, c: &Config, max_level: u32, position: &impl Fn(&[i64; 3]) -> Corner) -> Result<()> {
        let d = self.dimension;
        let offsets = child_offsets(d);
        let (mut faces, mut ranges) = (vec![], vec![]);
        for k in 0..d {
            let start = faces.len();
            let periodic = c.face_boundaries[2 * k].kind == Boundary::Periodic;
            for i in 0..self.len() {
                let key = self.keys[i];
                let scale = 1i64 << (max_level - key.level);
                let low = key.index.map(|v| v * scale);
                let upper = low[k] + scale;
                let mut emit = |left: usize, right: usize, low: [i64; 3], size: i64, at: i64| {
                    let high = low.map(|v| v + size);
                    let (a, b) = (position(&low), position(&high));
                    let mut center: Corner = std::array::from_fn(|j| 0.5 * (a[j] + b[j]));
                    let mut plane = low;
                    plane[k] = at;
                    center[k] = position(&plane)[k];
                    let area = area(c, k, center[k], &a, &b);
                    // Normal offsets are exact half widths, also across a
                    // periodic seam.
                    let offset = |leaf: usize, sign: f64| -> Corner {
                        if leaf == OUTSIDE {
                            return [0.0; 3];
                        }
                        let mut v = add(&center, &self.center(leaf), -1.0);
                        v[k] = sign * 0.5 * self.width(leaf)[k];
                        v
                    };
                    let offset = [offset(left, 1.0), offset(right, -1.0)];
                    let displacement = match (left, right) {
                        (OUTSIDE, _) => offset[1].map(|v| -2.0 * v),
                        (_, OUTSIDE) => offset[0].map(|v| 2.0 * v),
                        _ => add(&offset[0], &offset[1], -1.0),
                    };
                    faces.push(Face { left, right, area, offset, displacement });
                };
                if key.index[k] == 0 && !periodic {
                    emit(OUTSIDE, i, low, scale, low[k]);
                }
                let mut next = key;
                next.index[k] += 1;
                if next.index[k] == (c.counts_xyz[k] as i64) << key.level {
                    if !periodic {
                        emit(i, OUTSIDE, low, scale, upper);
                        continue;
                    }
                    next.index[k] = 0;
                }
                // The neighbor is at the same level, one coarser or one
                // finer; anything else violates the 2:1 balance.
                let coarser = || (key.level > 0).then(|| self.find(&next.parent())).flatten();
                if let Some(j) = self.find(&next).or_else(coarser) {
                    emit(i, j, low, scale, upper);
                    continue;
                }
                for bits in offsets.iter().filter(|b| b[k] == 0) {
                    let Some(j) = self.find(&next.child(bits)).filter(|_| scale > 1) else {
                        return invalid("Adaptive mesh must be face-balanced 2:1");
                    };
                    let half = scale / 2;
                    let corner = std::array::from_fn(|j| low[j] + bits[j] * half);
                    emit(i, j, corner, half, upper);
                }
            }
            ranges.push(start..faces.len());
        }
        (self.faces, self.ranges) = (faces, ranges);
        Ok(())
    }

    /// Group the faces by leaf and factor the gradient matrices.
    fn pair_leaves(&mut self) {
        let mut starts = vec![0; self.len() + 1];
        let sides = |f: &Face| [(f.left, false), (f.right, true)].into_iter().filter(|s| s.0 != OUTSIDE);
        for face in &self.faces {
            sides(face).for_each(|(leaf, _)| starts[leaf + 1] += 1);
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut next = starts.clone();
        self.pairs = vec![(0, false); *starts.last().unwrap()];
        for (k, face) in self.faces.iter().enumerate() {
            for (leaf, right) in sides(face) {
                self.pairs[next[leaf]] = (k, right);
                next[leaf] += 1;
            }
        }
        self.starts = starts;
        self.inverse = (0..self.len())
            .map(|leaf| {
                // Unused axes get a unit diagonal and stay decoupled.
                let mut m = [[0.0; 3]; 3];
                for (k, row) in m.iter_mut().enumerate().skip(self.dimension) {
                    row[k] = 1.0;
                }
                for &(f, _) in self.faces_of(leaf) {
                    let v = &self.faces[f].displacement;
                    let scale = 1.0 / dot(v, v);
                    for (row, a) in m.iter_mut().zip(v) {
                        row.iter_mut().zip(v).for_each(|(m, b)| *m += scale * a * b);
                    }
                }
                inverse(&m)
            })
            .collect();
    }
}

fn inverse(m: &[Corner; 3]) -> [Corner; 3] {
    let minor = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let determinant: f64 = (0..3).map(|j| m[0][j] * minor(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| minor(j, i) / determinant))
}

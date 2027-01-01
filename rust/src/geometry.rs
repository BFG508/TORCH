//! Orthogonal grids with exact finite-volume metric factors.

use crate::config::{Config, Geometry};
use crate::physics::Point;
use std::f64::consts::{PI, TAU};

/// Logical box of a cell, or of a face with zero width along its normal.
pub type Corner = [f64; 3];

/// Exact volume of a logical box.
pub fn volume(c: &Config, low: &Corner, high: &Corner) -> f64 {
    let d = c.dimension;
    let width = |k: usize| high[k] - low[k];
    let shell2 = (high[0].powi(2) - low[0].powi(2)) / 2.0;
    match (c.geometry, d) {
        (Geometry::Cartesian, _) => (0..d).map(width).product(),
        (Geometry::Spherical, _) => {
            let shell3 = (high[0].powi(3) - low[0].powi(3)) / 3.0;
            if d == 1 {
                return 4.0 * PI * shell3;
            }
            shell3 * (low[1].cos() - high[1].cos()) * if d == 3 { width(2) } else { TAU }
        }
        (_, 1) => TAU * shell2,
        (Geometry::Cylindrical, 2) => TAU * shell2 * width(1),
        _ => shell2 * (1..d).map(width).product::<f64>(),
    }
}

/// Exact area of the face at `position` along `direction`.
pub fn area(c: &Config, direction: usize, position: f64, low: &Corner, high: &Corner) -> f64 {
    let d = c.dimension;
    let width = |k: usize| high[k] - low[k];
    let shell2 = (high[0].powi(2) - low[0].powi(2)) / 2.0;
    match (c.geometry, d, direction) {
        (Geometry::Cartesian, _, _) => (0..d).filter(|&k| k != direction).map(width).product(),
        (Geometry::Spherical, 1, _) => 4.0 * PI * position.powi(2),
        (_, 1, _) => TAU * position,
        (Geometry::Spherical, _, _) => {
            let azimuth = if d == 3 { width(2) } else { TAU };
            match direction {
                0 => position.powi(2) * (low[1].cos() - high[1].cos()) * azimuth,
                1 => shell2 * position.sin() * azimuth,
                _ => shell2 * width(1),
            }
        }
        (Geometry::Cylindrical, 2, 0) => TAU * position * width(1),
        (Geometry::Cylindrical, 2, _) => TAU * shell2,
        (_, _, 0) => position * (1..d).map(width).product::<f64>(),
        (_, _, 1) => width(0) * if d == 3 { width(2) } else { 1.0 },
        _ => shell2 * width(1),
    }
}

/// Pressure and inertial momentum sources of curved local bases.
///
/// `divergence` holds the discrete divergence of each coordinate unit
/// vector, which keeps uniform rest states balanced.
#[inline]
pub fn metric_source(c: &Config, p: &Point, divergence: &Corner) -> Corner {
    let (rho, pressure, radial) = (p[0], p[4], divergence[0]);
    let mut out = [pressure * radial, 0.0, 0.0];
    if c.geometry == Geometry::Spherical {
        let inverse = radial / 2.0;
        out[0] += rho * (p[2] * p[2] + p[3] * p[3]) * inverse;
        if c.dimension >= 2 {
            let polar = divergence[1];
            out[1] = pressure * polar - rho * p[1] * p[2] * inverse + rho * p[3] * p[3] * polar;
            out[2] = -rho * p[3] * (p[1] * inverse + p[2] * polar);
        }
    } else if c.azimuthal_axis().is_some() {
        out[0] += rho * p[2] * p[2] * radial;
        out[1] = -rho * p[1] * p[2] * radial;
    }
    out
}

/// Map logical coordinates to Cartesian positions.
pub fn map_point(c: &Config, x: Corner) -> Corner {
    match (c.geometry, c.dimension) {
        (Geometry::Cartesian, _) | (_, 1) => x,
        (Geometry::Spherical, d) => {
            let phi = if d == 3 { x[2] } else { 0.0 };
            [x[0] * x[1].sin() * phi.cos(), x[0] * x[1].sin() * phi.sin(), x[0] * x[1].cos()]
        }
        (Geometry::Cylindrical, 2) => [x[0], 0.0, x[1]],
        _ => [x[0] * x[1].cos(), x[0] * x[1].sin(), x[2]],
    }
}

/// Rotate local velocity components at logical position `x`.
pub fn cartesian_velocity(c: &Config, x: &Corner, p: &Point) -> Corner {
    let v = [p[1], p[2], p[3]];
    let (sin, cos) = x[1].sin_cos();
    match (c.geometry, c.dimension) {
        (Geometry::Cartesian, _) | (_, 1) => v,
        (Geometry::Cylindrical, 2) => [v[0], 0.0, v[1]],
        (Geometry::Spherical, d) => {
            let phi = if d == 3 { x[2] } else { 0.0 };
            let planar = v[0] * sin + v[1] * cos;
            [
                planar * phi.cos() - v[2] * phi.sin(),
                planar * phi.sin() + v[2] * phi.cos(),
                v[0] * cos - v[1] * sin,
            ]
        }
        _ => [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos, v[2]],
    }
}

/// One value per cell or face, or a single value for all of them.
#[derive(Clone)]
pub enum Measure {
    Constant(f64),
    Each(Vec<f64>),
}

impl Measure {
    #[inline(always)]
    pub fn get(&self, i: usize) -> f64 {
        match self {
            Measure::Constant(v) => *v,
            Measure::Each(v) => v[i],
        }
    }
}

/// Volumes, areas and edges of a uniform logical grid, x fastest.
#[derive(Clone)]
pub struct Metrics {
    pub edges: Vec<Vec<f64>>,
    pub volumes: Measure,
    /// Face areas per direction; that axis has one more entry.
    pub areas: Vec<Measure>,
    /// Empty on Cartesian grids, which need no metric source.
    pub divergence: Vec<Corner>,
}

impl Metrics {
    pub fn new(c: &Config) -> Self {
        let d = c.dimension;
        let counts = &c.counts_xyz;
        let edge = |k: usize, i: usize| {
            let (o, l, n) = (c.origins_xyz[k], c.lengths_xyz[k], counts[k]);
            if i == n { o + l } else { o + i as f64 * (l / n as f64) }
        };
        let edges: Vec<Vec<f64>> = (0..d).map(|k| (0..=counts[k]).map(|i| edge(k, i)).collect()).collect();
        if c.geometry == Geometry::Cartesian {
            let width: Vec<f64> = (0..d).map(|k| c.lengths_xyz[k] / counts[k] as f64).collect();
            let others =
                |a: usize| width.iter().enumerate().filter(|(k, _)| *k != a).map(|(_, w)| w).product();
            return Self {
                volumes: Measure::Constant(width.iter().product()),
                areas: (0..d).map(|a| Measure::Constant(others(a))).collect(),
                divergence: vec![],
                edges,
            };
        }
        let bounds = |index: &[usize; 3]| {
            let (mut low, mut high) = ([0.0; 3], [0.0; 3]);
            for k in 0..d {
                low[k] = edges[k][index[k]];
                high[k] = edges[k][(index[k] + 1).min(counts[k])];
            }
            (low, high)
        };
        let cells = indices(counts);
        let volumes: Vec<f64> = cells.iter().map(&bounds).map(|(l, h)| volume(c, &l, &h)).collect();
        let areas = (0..d)
            .map(|k| {
                let mut shape = counts.clone();
                shape[k] += 1;
                let face = |i: &[usize; 3]| {
                    let (low, high) = bounds(i);
                    area(c, k, low[k], &low, &high)
                };
                Measure::Each(indices(&shape).iter().map(face).collect())
            })
            .collect();
        let divergence = cells
            .iter()
            .zip(&volumes)
            .map(|(i, v)| {
                let (low, high) = bounds(i);
                let mut out = [0.0; 3];
                for k in 0..d {
                    out[k] = (area(c, k, high[k], &low, &high) - area(c, k, low[k], &low, &high)) / v;
                }
                out
            })
            .collect();
        Self { edges, volumes: Measure::Each(volumes), areas, divergence }
    }

    /// Logical cell centers along one axis.
    pub fn centers(&self, axis: usize) -> Vec<f64> {
        self.edges[axis].windows(2).map(|e| 0.5 * (e[0] + e[1])).collect()
    }
}

/// All multi-indices of a grid, x fastest; unused axes stay at zero.
pub fn indices(counts: &[usize]) -> Vec<[usize; 3]> {
    let n = |k: usize| counts.get(k).copied().unwrap_or(1);
    let mut out = Vec::with_capacity(n(0) * n(1) * n(2));
    for z in 0..n(2) {
        for y in 0..n(1) {
            out.extend((0..n(0)).map(|x| [x, y, z]));
        }
    }
    out
}

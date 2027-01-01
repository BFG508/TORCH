//! Initial states: the preset catalog and the geometry templates.

use crate::config::{Config, Geometry};
use crate::error::{Result, invalid};
use crate::geometry::indices;
use crate::physics::{Limiter, named};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::LazyLock;

/// Overrides of the primitive state inside a region.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    density: Option<f64>,
    velocity: Option<Vec<f64>>,
    pressure: Option<f64>,
    /// Reactant mass fraction.
    reactant: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "shape", rename_all = "lowercase")]
enum Region {
    Halfspace { axis: usize, below: f64, state: Patch },
    Sphere { center: Vec<f64>, radius: f64, state: Patch },
    Box { min: Vec<Option<f64>>, max: Vec<Option<f64>>, state: Patch },
}

impl Region {
    fn inside(&self, x: &[f64; 3]) -> Option<&Patch> {
        let (inside, state) = match self {
            Region::Halfspace { axis, below, state } => (x[*axis] <= *below, state),
            Region::Sphere { center, radius, state } => {
                let distance: f64 = center.iter().zip(x).map(|(c, x)| (x - c).powi(2)).sum();
                (distance <= radius.powi(2), state)
            }
            Region::Box { min, max, state } => {
                let above = min.iter().zip(x).all(|(m, x)| m.is_none_or(|m| *x >= m));
                (above && max.iter().zip(x).all(|(m, x)| m.is_none_or(|m| *x < m)), state)
            }
        };
        inside.then_some(state)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub id: String,
    pub title: String,
    pub description: String,
    pub dimension: usize,
    pub cells: Vec<usize>,
    pub lengths: Vec<f64>,
    pub t_end: f64,
    pub cfl: f64,
    pub limiter: Limiter,
    pub gamma: f64,
    pub reactive: bool,
    pub mixture: Option<String>,
    /// Has an exact solution as a 1D Riemann problem.
    pub riemann: bool,
    pub boundaries: Value,
    background: Patch,
    regions: Vec<Region>,
}

static CATALOG: LazyLock<Vec<Preset>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Catalog {
        presets: Vec<Preset>,
    }
    serde_json::from_str::<Catalog>(include_str!("presets.json")).expect("valid embedded catalog").presets
});

pub fn presets() -> &'static [Preset] {
    &CATALOG
}

pub fn preset(name: &str) -> Result<&'static Preset> {
    match presets().iter().find(|p| p.id == name) {
        Some(preset) => Ok(preset),
        None => invalid(format!("Unknown preset '{name}'")),
    }
}

/// Logical centers of all cells, x fastest.
pub fn cell_centers(c: &Config) -> Vec<[f64; 3]> {
    let center = |k: usize, i: usize| {
        if k < c.dimension {
            c.origins_xyz[k] + (i as f64 + 0.5) * c.lengths_xyz[k] / c.counts_xyz[k] as f64
        } else {
            0.0
        }
    };
    indices(&c.counts_xyz).iter().map(|i| std::array::from_fn(|k| center(k, i[k]))).collect()
}

impl Preset {
    /// Left and right `[rho, u, p]` and the interface position, as a
    /// fraction of the length, of a 1D Riemann preset.
    pub fn riemann_states(&self) -> Result<([f64; 3], [f64; 3], f64)> {
        let (true, [Region::Halfspace { below, state, .. }]) = (self.riemann, self.regions.as_slice()) else {
            return invalid(format!("'{}' is not a 1D Riemann preset", self.id));
        };
        let pick = |p: &Patch, or: [f64; 3]| {
            let velocity = p.velocity.as_ref().map_or(or[1], |v| v[0]);
            [p.density.unwrap_or(or[0]), velocity, p.pressure.unwrap_or(or[2])]
        };
        let right = pick(&self.background, [0.0; 3]);
        Ok((pick(state, right), right, *below))
    }

    /// Primitive fields on the grid of `config`.
    pub fn primitive(&self, config: &Config) -> Result<Vec<Vec<f64>>> {
        let d = self.dimension;
        if config.dimension != d {
            return invalid(format!("Preset '{}' is {d}D", self.id));
        }
        let centers = cell_centers(config);
        let mut out = vec![vec![0.0; centers.len()]; d + 2];
        for (i, x) in centers.iter().enumerate() {
            for patch in
                std::iter::once(&self.background).chain(self.regions.iter().filter_map(|r| r.inside(x)))
            {
                if let Some(v) = patch.density {
                    out[0][i] = v;
                }
                for (k, v) in patch.velocity.iter().flatten().enumerate() {
                    out[k + 1][i] = *v;
                }
                if let Some(v) = patch.pressure {
                    out[d + 1][i] = v;
                }
            }
        }
        Ok(out)
    }

    /// Initial reactant fraction on the grid of `config`.
    pub fn reactant(&self, config: &Config) -> Vec<f64> {
        let value = |x: &[f64; 3]| {
            let inside = self.regions.iter().filter_map(|r| r.inside(x)?.reactant).next_back();
            inside.or(self.background.reactant).unwrap_or(1.0)
        };
        cell_centers(config).iter().map(value).collect()
    }
}

named!(
    /// Initial states that work on every geometry.
    TemplateName {
        Uniform = "uniform", RadialBlast = "radial_blast", RotatingEquilibrium = "rotating_equilibrium"
    }
);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Template {
    pub name: TemplateName,
    #[serde(default = "one")]
    pub density: f64,
    #[serde(default = "atmosphere")]
    pub pressure: f64,
    #[serde(default, deserialize_with = "crate::case::list", skip_serializing_if = "Option::is_none")]
    pub velocities: Option<Vec<f64>>,
    /// Solid rotation rate [rad/s] of the rotating equilibrium.
    #[serde(default = "twenty")]
    pub rotation: f64,
}

fn one() -> f64 {
    1.0
}

fn atmosphere() -> f64 {
    101325.0
}

fn twenty() -> f64 {
    20.0
}

impl Template {
    pub fn new(name: TemplateName) -> Self {
        Self { name, density: one(), pressure: atmosphere(), velocities: None, rotation: twenty() }
    }

    pub fn primitive(&self, c: &Config) -> Result<Vec<Vec<f64>>> {
        let d = c.dimension;
        let velocities = self.velocities.clone().unwrap_or(vec![0.0; d]);
        if velocities.len() != d {
            return invalid("Enter one local velocity per active axis");
        }
        if !(self.density > 0.0 && self.pressure > 0.0) {
            return invalid("Density and pressure must be positive");
        }
        let centers = cell_centers(c);
        let n = centers.len();
        let mut out = vec![vec![self.density; n]];
        out.extend(velocities.iter().map(|&v| vec![v; n]));
        out.push(vec![self.pressure; n]);
        match self.name {
            TemplateName::Uniform => {}
            TemplateName::RadialBlast => {
                let edge = c.origins_xyz[0] + 0.25 * c.lengths_xyz[0];
                for (p, x) in out[d + 1].iter_mut().zip(&centers) {
                    *p *= if x[0] < edge { 10.0 } else { 1.0 };
                }
            }
            TemplateName::RotatingEquilibrium => {
                let Some(azimuth) = c.azimuthal_axis() else {
                    return invalid("Rotating equilibrium requires an azimuthal coordinate");
                };
                for (i, x) in centers.iter().enumerate() {
                    let arm = if c.geometry == Geometry::Spherical { x[0] * x[1].sin() } else { x[0] };
                    let speed = self.rotation * arm;
                    (1..=d).for_each(|k| out[k][i] = 0.0);
                    out[azimuth + 1][i] = speed;
                    out[d + 1][i] += 0.5 * self.density * speed.powi(2);
                }
            }
        }
        Ok(out)
    }
}

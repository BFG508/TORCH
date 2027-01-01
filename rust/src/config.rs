//! Validated run configuration, shared by sessions, files and desktop.

use crate::chemistry::Chemistry;
use crate::error::{Result, invalid};
use crate::physics::{Flux, Kinetics, Limiter, Point, named};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

named!(
    /// Logical coordinate system of a grid.
    Geometry { Cartesian = "cartesian", Cylindrical = "cylindrical", Annular = "annular", Spherical = "spherical" }
);
named!(
    /// Boundary condition of one domain face.
    Boundary {
        Outflow = "outflow", Wall = "wall", Periodic = "periodic", Inflow = "inflow",
        PressureOutlet = "pressure_outlet", StagnationInlet = "stagnation_inlet"
    }
);

/// Condition of one face with its data.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    #[serde(rename = "type")]
    pub kind: Boundary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primitive: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backflow: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_pressure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gas_constant: Option<f64>,
    /// Expand to the interior pressure and close when it is higher.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub one_way: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

impl Face {
    pub fn new(kind: Boundary) -> Self {
        Self { kind, ..Self::default() }
    }

    /// Incoming reactant and induction fractions.
    pub fn mix(&self) -> [f64; 2] {
        [self.lambda.unwrap_or(1.0), self.beta.unwrap_or(1.0)]
    }

    fn validate(
        &mut self,
        direction: usize,
        high: bool,
        dimension: usize,
        gas: Option<&Chemistry>,
    ) -> Result<()> {
        use Boundary::*;
        let reservoir = [self.total_pressure, self.total_temperature, self.gas_constant];
        if self.primitive.is_some() && self.kind != Inflow
            || (self.pressure.is_some() || self.backflow.is_some()) && self.kind != PressureOutlet
            || (self.one_way || reservoir.iter().any(Option::is_some)) && self.kind != StagnationInlet
        {
            return invalid("Unknown boundary parameters");
        }
        if self.mix().iter().any(|v| !(0.0..=1.0).contains(v)) {
            return invalid("Boundary fractions must lie in [0,1]");
        }
        for state in [&self.primitive, &self.backflow].into_iter().flatten() {
            if state.len() != dimension + 2
                || state.iter().any(|v| !v.is_finite())
                || state[0] <= 0.0
                || state[dimension + 1] <= 0.0
            {
                return invalid("Invalid boundary primitive state");
            }
            if state[direction + 1] * if high { 1.0 } else { -1.0 } >= 0.0 {
                return invalid("Inlet/backflow velocity must point into the domain");
            }
        }
        let needed = match self.kind {
            Inflow if self.primitive.is_none() => return invalid("Inflow requires primitive state"),
            PressureOutlet => vec![self.pressure],
            StagnationInlet => {
                let fraction = self.mix()[0];
                self.gas_constant.get_or_insert_with(|| gas.map_or(287.0, |g| g.gas_constant(fraction)));
                vec![self.total_pressure, self.total_temperature, self.gas_constant]
            }
            _ => vec![],
        };
        if needed.iter().any(|v| !v.is_some_and(|v| v.is_finite() && v > 0.0)) {
            return invalid("Boundary pressures, temperatures and gas constant must be positive");
        }
        Ok(())
    }
}

/// Adaptive mesh options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Amr {
    pub max_level: u32,
    pub min_level: u32,
    pub refine_threshold: f64,
    pub coarsen_threshold: f64,
    pub regrid_every: u64,
    pub max_cells: usize,
    pub order: u32,
}

impl Default for Amr {
    fn default() -> Self {
        Self {
            max_level: 2,
            min_level: 0,
            refine_threshold: 0.08,
            coarsen_threshold: 0.02,
            regrid_every: 3,
            max_cells: 100_000,
            order: 2,
        }
    }
}

impl Amr {
    pub fn validate(&self) -> Result<()> {
        if self.min_level > self.max_level
            || self.max_level > 8
            || self.regrid_every < 1
            || !(2..=2_000_000).contains(&self.max_cells)
            || !(1..=2).contains(&self.order)
        {
            return invalid("Invalid AMR levels, interval, capacity or order");
        }
        let (low, high) = (self.coarsen_threshold, self.refine_threshold);
        if !(0.0 <= low && low < high && high <= 1.0) {
            return invalid("Require 0 <= coarsen threshold < refine <= 1");
        }
        Ok(())
    }
}

pub const MAX_STEPS: u64 = 100_000;

/// Complete description of a run, as stored in checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub dimension: usize,
    pub counts_xyz: Vec<usize>,
    pub lengths_xyz: Vec<f64>,
    pub origins_xyz: Vec<f64>,
    pub geometry: Geometry,
    /// x_min, x_max, y_min, ... in logical order.
    pub face_boundaries: Vec<Face>,
    pub t_end: f64,
    pub cfl: f64,
    pub gamma: f64,
    pub limiter: Limiter,
    pub flux: Flux,
    pub reactive: bool,
    pub kinetic_model: Kinetics,
    pub max_steps: u64,
    /// Present exactly in reactive runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chemistry: Option<Chemistry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amr: Option<Amr>,
}

/// Logical face names in storage order.
pub fn face_keys(dimension: usize) -> Vec<String> {
    "xyz"[..dimension].chars().flat_map(|a| [format!("{a}_min"), format!("{a}_max")]).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-14
}

impl Config {
    /// A grid with the numerical defaults and geometry-dependent faces.
    pub fn new(geometry: Geometry, counts: &[usize], lengths: &[f64], origins: &[f64]) -> Self {
        let mut config = Self {
            dimension: counts.len(),
            counts_xyz: counts.to_vec(),
            lengths_xyz: lengths.to_vec(),
            origins_xyz: origins.to_vec(),
            geometry,
            face_boundaries: vec![],
            t_end: 1e-4,
            cfl: 0.4,
            gamma: 1.4,
            limiter: Limiter::VanLeer,
            flux: Flux::Hllc,
            reactive: false,
            kinetic_model: Kinetics::Arrhenius,
            max_steps: MAX_STEPS,
            chemistry: None,
            amr: None,
        };
        config.face_boundaries = config.default_faces();
        config
    }

    pub fn cells(&self) -> usize {
        self.counts_xyz.iter().product()
    }

    /// Heat-capacity ratio at a reactant fraction.
    #[inline(always)]
    pub fn gas_gamma(&self, fraction: f64) -> f64 {
        self.chemistry.as_ref().map_or(self.gamma, |c| c.gamma(fraction))
    }

    /// Number of transported fractions.
    pub fn fractions(&self) -> usize {
        match (self.reactive, self.kinetic_model) {
            (false, _) => 0,
            (true, Kinetics::Arrhenius) => 1,
            (true, Kinetics::Znd) => 2,
        }
    }

    pub fn coordinates(&self) -> &'static [&'static str] {
        let names: &[&str] = match self.geometry {
            Geometry::Cartesian => &["x", "y", "z"],
            Geometry::Spherical => &["r", "theta", "phi"],
            Geometry::Cylindrical if self.dimension == 2 => &["r", "z"],
            _ => &["r", "theta", "z"],
        };
        &names[..self.dimension]
    }

    pub fn component_names(&self) -> Vec<String> {
        let momentum = self.coordinates().iter().map(|a| format!("momentum_{a}"));
        std::iter::once("rho".to_string()).chain(momentum).chain(["energy".to_string()]).collect()
    }

    /// Axis that may be periodic over a full turn.
    pub fn azimuthal_axis(&self) -> Option<usize> {
        match (self.geometry, self.dimension) {
            (Geometry::Spherical, 3) => Some(2),
            (Geometry::Annular, 2 | 3) | (Geometry::Cylindrical, 3) => Some(1),
            _ => None,
        }
    }

    fn upper(&self, axis: usize) -> f64 {
        self.origins_xyz[axis] + self.lengths_xyz[axis]
    }

    /// Outflow, walls at the radial origin and poles, and a periodic
    /// azimuth on a complete turn.
    pub fn default_faces(&self) -> Vec<Face> {
        let mut faces = vec![Face::default(); 2 * self.dimension];
        if self.geometry == Geometry::Cartesian {
            return faces;
        }
        let wall = || Face::new(Boundary::Wall);
        if self.origins_xyz[0] == 0.0 {
            faces[0] = wall();
        }
        if self.geometry == Geometry::Spherical && self.dimension >= 2 {
            if self.origins_xyz[1] == 0.0 {
                faces[2] = wall();
            }
            if close(self.upper(1), PI) {
                faces[3] = wall();
            }
        }
        if let Some(a) = self.azimuthal_axis()
            && close(self.lengths_xyz[a], TAU)
        {
            faces[2 * a] = Face::new(Boundary::Periodic);
            faces[2 * a + 1] = Face::new(Boundary::Periodic);
        }
        faces
    }

    fn validate_grid(&self) -> Result<()> {
        let d = self.dimension;
        if !(1..=3).contains(&d) {
            return invalid("Invalid dimension");
        }
        if [self.counts_xyz.len(), self.lengths_xyz.len(), self.origins_xyz.len()] != [d; 3] {
            return invalid("Incomplete mesh metadata");
        }
        if self.counts_xyz.iter().any(|&n| n < 2) {
            return invalid("Each active axis needs at least two cells");
        }
        if self.lengths_xyz.iter().any(|&l| !l.is_finite() || l <= 0.0) {
            return invalid("Lengths must be finite and positive");
        }
        if self.origins_xyz.iter().any(|o| !o.is_finite()) {
            return invalid("One finite origin per logical coordinate is required");
        }
        if self.geometry == Geometry::Cartesian {
            return Ok(());
        }
        let inner = self.origins_xyz[0];
        if inner < 0.0 || self.geometry == Geometry::Annular && inner <= 0.0 {
            return invalid("Radius must be nonnegative; an annulus needs a positive inner radius");
        }
        if self.geometry == Geometry::Cylindrical && d == 3 && inner == 0.0 {
            return invalid("3D cylindrical grids require a positive inner radius");
        }
        if self.geometry == Geometry::Spherical && d >= 2 {
            let (low, high) = (self.origins_xyz[1], self.upper(1));
            if low < 0.0 || high > PI + 1e-14 {
                return invalid("Spherical theta must lie in [0, pi]");
            }
            // A 3D pole or origin needs connectivity across the singularity.
            if d == 3 && (inner == 0.0 || low <= 0.0 || high >= PI) {
                return invalid("3D spherical grids require r>0 and 0<theta<pi (shell/wedge)");
            }
        }
        if let Some(a) = self.azimuthal_axis() {
            if self.lengths_xyz[a] > TAU + 1e-14 {
                return invalid("Azimuthal extent cannot exceed 2*pi");
            }
            if self.lengths_xyz[a] / self.counts_xyz[a] as f64 >= PI {
                return invalid("Azimuthal cells must span less than pi radians");
            }
        }
        Ok(())
    }

    fn validate_faces(&mut self) -> Result<()> {
        let d = self.dimension;
        if self.face_boundaries.len() != 2 * d {
            return invalid("Require one boundary per face");
        }
        for (i, face) in self.face_boundaries.iter_mut().enumerate() {
            face.validate(i / 2, i % 2 == 1, d, self.chemistry.as_ref())?;
        }
        let is = |i: usize, kind: Boundary| self.face_boundaries[i].kind == kind;
        let periodic = |axis: usize| is(2 * axis, Boundary::Periodic);
        if (0..d).any(|a| periodic(a) != is(2 * a + 1, Boundary::Periodic)) {
            return invalid("Periodic boundaries must be paired on an axis");
        }
        if self.geometry == Geometry::Cartesian {
            return Ok(());
        }
        if periodic(0) {
            return invalid("Radius cannot be periodic");
        }
        if self.origins_xyz[0] == 0.0 && !is(0, Boundary::Wall) {
            return invalid("The radial origin requires a reflective wall");
        }
        if self.geometry == Geometry::Spherical && d >= 2 {
            if self.origins_xyz[1] == 0.0 && !is(2, Boundary::Wall)
                || close(self.upper(1), PI) && !is(3, Boundary::Wall)
            {
                return invalid("A spherical pole requires a reflective wall");
            }
            if periodic(1) {
                return invalid("Polar theta cannot be periodic");
            }
        }
        if let Some(a) = self.azimuthal_axis()
            && periodic(a)
            && !close(self.lengths_xyz[a], TAU)
        {
            return invalid("Azimuthal periodicity requires a complete 2*pi domain");
        }
        Ok(())
    }

    /// Check everything and fill in the default reservoir gas constant.
    pub fn validate(&mut self) -> Result<()> {
        self.validate_grid()?;
        if !(self.cfl > 0.0 && self.cfl <= 0.5) {
            return invalid("CFL must lie in (0, 0.5]");
        }
        if !self.t_end.is_finite() || self.t_end < 0.0 {
            return invalid("End time must be finite and nonnegative");
        }
        if !self.gamma.is_finite() || self.gamma <= 1.0 {
            return invalid("gamma must be finite and greater than one");
        }
        if self.max_steps < 1 {
            return invalid("Invalid maximum steps");
        }
        if let Some(amr) = &self.amr {
            amr.validate()?;
        }
        if self.reactive != self.chemistry.is_some() {
            return invalid("Exactly the reactive runs need a chemistry");
        }
        if let Some(chemistry) = &self.chemistry {
            chemistry.validate()?;
        }
        self.validate_faces()
    }

    /// Spread `[rho, u_1 .. u_d, p]` over the fixed point layout.
    pub fn point(&self, state: &[f64]) -> Point {
        let d = self.dimension;
        let mut p = [0.0; 5];
        p[..=d].copy_from_slice(&state[..=d]);
        p[4] = state[d + 1];
        p
    }
}

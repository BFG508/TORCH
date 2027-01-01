//! Inputs of the setup form, independent of the window.

use crate::case::{Case, apply_boundaries};
use crate::chemistry::{Chemistry, mixtures};
use crate::config::{Amr, Boundary, Config, Face, Geometry, face_keys};
use crate::error::Result;
use crate::physics::{Flux, Kinetics, Limiter};
use crate::presets::{Template, TemplateName, preset, presets};
use crate::session::Simulation;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Everything the form edits. Axis values beyond the dimension are unused.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub dimension: usize,
    pub geometry: Geometry,
    /// A preset or template name.
    pub initial: String,
    pub counts: [usize; 3],
    pub lengths: [f64; 3],
    pub origins: [f64; 3],
    pub t_end: f64,
    pub cfl: f64,
    pub gamma: f64,
    pub limiter: Limiter,
    pub flux: Flux,
    pub reactive: bool,
    pub kinetics: Kinetics,
    pub chemistry: Chemistry,
    pub fractions: [f64; 2],
    pub density: f64,
    pub pressure: f64,
    pub velocities: [f64; 3],
    pub rotation: f64,
    /// Face conditions that replace those of the preset and geometry.
    pub edits: BTreeMap<usize, Face>,
    pub workers: usize,
    pub adaptive: bool,
    pub amr: Amr,
}

/// Initial conditions offered for a grid.
pub fn initial_names(dimension: usize, geometry: Geometry) -> Vec<&'static str> {
    let mut names = vec![];
    if geometry == Geometry::Cartesian {
        names.extend(presets().iter().filter(|p| p.dimension == dimension).map(|p| p.id.as_str()));
    }
    let azimuth =
        Config::new(geometry, &[2, 2, 2][..dimension], &[1.0; 3][..dimension], &[0.0; 3][..dimension])
            .azimuthal_axis();
    let fits = |t: &&TemplateName| **t != TemplateName::RotatingEquilibrium || azimuth.is_some();
    names.extend(TemplateName::ALL.iter().filter(fits).map(|t| t.name()));
    names
}

/// A mixture of the catalog.
pub fn gas(name: Option<&str>) -> Chemistry {
    Chemistry::new(name, &Map::new()).expect("valid embedded catalog")
}

fn fill<T: Copy>(target: &mut [T; 3], values: &[T]) {
    target[..values.len()].copy_from_slice(values);
}

impl Spec {
    /// Interactive mesh sizes on a valid domain.
    pub fn new(dimension: usize, geometry: Geometry) -> Self {
        use Geometry::*;
        let (mut lengths, mut origins) = ([1.0; 3], [0.0; 3]);
        if geometry == Annular || dimension == 3 && geometry != Cartesian {
            (lengths[0], origins[0]) = (0.5, 0.5);
        }
        match (geometry, dimension) {
            (Annular, 2 | 3) | (Cylindrical, 3) => lengths[1] = TAU,
            (Spherical, 2) => lengths[1] = PI,
            (Spherical, 3) => (lengths, origins) = ([0.5, PI - 0.4, TAU], [0.5, 0.2, 0.0]),
            _ => {}
        }
        let mut spec = Self {
            dimension,
            geometry,
            initial: String::new(),
            counts: [[100, 2, 2], [40, 32, 2], [20, 16, 12]][dimension - 1],
            lengths,
            origins,
            t_end: 1e-4,
            cfl: 0.4,
            gamma: 1.4,
            limiter: Limiter::VanLeer,
            flux: Flux::Hllc,
            reactive: false,
            kinetics: Kinetics::Arrhenius,
            chemistry: gas(None),
            fractions: [1.0; 2],
            density: 1.0,
            pressure: 101325.0,
            velocities: [0.0; 3],
            rotation: 20.0,
            edits: BTreeMap::new(),
            workers: 1,
            adaptive: false,
            amr: Amr::default(),
        };
        let cartesian = ["sod_standard", "explosion_2d", "explosion_3d"][dimension - 1];
        spec.select(if geometry == Cartesian { cartesian } else { "uniform" });
        spec
    }

    /// Choose initial data and take over the mesh and physics a preset
    /// proposes.
    pub fn select(&mut self, name: &str) {
        self.initial = name.into();
        self.edits.clear();
        let Ok(p) = preset(name) else {
            (self.reactive, self.t_end) = (false, 1e-4);
            return;
        };
        fill(&mut self.counts, &p.cells);
        fill(&mut self.lengths, &p.lengths);
        self.origins = [0.0; 3];
        (self.t_end, self.cfl, self.limiter) = (p.t_end, p.cfl, p.limiter);
        (self.gamma, self.reactive) = (p.gamma, p.reactive);
        self.chemistry = gas(p.mixture.as_deref());
    }

    /// Names of the active axes.
    pub fn geometry_axes(&self) -> &'static [&'static str] {
        let d = self.dimension;
        Config::new(self.geometry, &self.counts[..d], &self.lengths[..d], &self.origins[..d]).coordinates()
    }

    pub fn template(&self) -> Option<TemplateName> {
        self.initial.parse().ok()
    }

    /// Show a loaded session, whose initial data are not known.
    pub fn from_session(session: &Simulation) -> Self {
        let c = &session.config;
        let mut spec = Self::new(c.dimension, c.geometry);
        spec.select("uniform");
        fill(&mut spec.counts, &c.counts_xyz);
        fill(&mut spec.lengths, &c.lengths_xyz);
        fill(&mut spec.origins, &c.origins_xyz);
        Self {
            t_end: c.t_end,
            cfl: c.cfl,
            gamma: c.gamma,
            limiter: c.limiter,
            flux: c.flux,
            reactive: c.reactive,
            kinetics: c.kinetic_model,
            chemistry: c.chemistry.clone().unwrap_or_else(|| gas(None)),
            edits: c.face_boundaries.iter().cloned().enumerate().collect(),
            workers: session.exec.workers(),
            adaptive: c.amr.is_some(),
            amr: c.amr.clone().unwrap_or_default(),
            ..spec
        }
    }

    /// Conditions of all faces: geometry, then preset, then edits.
    pub fn faces(&self) -> Vec<Face> {
        let d = self.dimension;
        let mut c = Config::new(self.geometry, &self.counts[..d], &self.lengths[..d], &self.origins[..d]);
        if let (Geometry::Cartesian, Ok(p)) = (self.geometry, preset(&self.initial)) {
            apply_boundaries(&mut c, &p.boundaries).expect("valid embedded catalog");
        }
        for (i, face) in &self.edits {
            c.face_boundaries[*i] = face.clone();
        }
        c.face_boundaries
    }

    /// Edit one face; periodicity always covers both faces of an axis.
    pub fn set_face(&mut self, index: usize, face: Face) {
        let opposite = index ^ 1;
        if face.kind == Boundary::Periodic {
            self.edits.insert(opposite, Face::new(Boundary::Periodic));
        } else if self.faces()[opposite].kind == Boundary::Periodic {
            self.edits.insert(opposite, Face::new(Boundary::Outflow));
        }
        self.edits.insert(index, face);
    }

    /// Prescribed state that a face starts from when it needs one.
    pub fn face_state(&self, index: usize) -> Vec<f64> {
        let mut state = vec![0.0; self.dimension + 2];
        state[0] = 1.0;
        state[index / 2 + 1] = if index % 2 == 0 { 10.0 } else { -10.0 };
        state[self.dimension + 1] = 101325.0;
        state
    }

    /// The portable case of this form.
    pub fn case(&self) -> Result<Case> {
        let d = self.dimension;
        let mut boundaries = Map::new();
        for (key, face) in face_keys(d).into_iter().zip(self.faces()) {
            boundaries.insert(key, serde_json::to_value(face)?);
        }
        let template = self.template().map(|name| Template {
            name,
            density: self.density,
            pressure: self.pressure,
            velocities: Some(self.velocities[..d].to_vec()),
            rotation: self.rotation,
        });
        let znd = self.reactive && self.kinetics == Kinetics::Znd;
        let known = mixtures().iter().any(|m| m.id == self.chemistry.mixture);
        let Value::Object(mut chemistry) = serde_json::to_value(&self.chemistry)? else { unreachable!() };
        chemistry.retain(|key, _| key != "mixture" && (!known || key == "reaction_cfl"));
        Ok(Case {
            format: Some("TORCH case".into()),
            version: Some(1),
            preset: template.is_none().then(|| self.initial.clone()),
            template,
            cells: Some(self.counts[..d].to_vec()),
            lengths: Some(self.lengths[..d].to_vec()),
            origins: Some(self.origins[..d].to_vec()),
            geometry: Some(self.geometry),
            boundaries: Some(Value::Object(boundaries)),
            t_end: Some(self.t_end),
            cfl: Some(self.cfl),
            gamma: Some(self.gamma),
            limiter: Some(self.limiter),
            flux: Some(self.flux),
            reactive: Some(self.reactive),
            kinetic_model: Some(self.kinetics),
            mixture: (self.reactive && known).then(|| self.chemistry.mixture.clone()),
            chemistry: self.reactive.then_some(chemistry),
            // A preset may hold burned gas.
            lambda: (self.reactive && self.fractions[0] != 1.0).then_some(self.fractions[0]),
            beta: znd.then_some(self.fractions[1]),
            adaptive: self.adaptive.then(|| self.amr.clone()),
            workers: Some(self.workers),
            ..Case::default()
        })
    }

    /// Preset whose exact Riemann solution applies to this form.
    pub fn riemann(&self) -> Option<String> {
        let known = preset(&self.initial).is_ok_and(|p| p.riemann);
        (known && !self.reactive && !self.adaptive).then(|| self.initial.clone())
    }
}

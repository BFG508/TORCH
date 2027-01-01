//! Portable case files: build, run and report one simulation.

use crate::analysis::{Probes, conservation_report, exit_thrust, riemann_errors};
use crate::chemistry::Chemistry;
use crate::config::{Amr, Config, Face, Geometry, face_keys};
use crate::detonation::detonation_report;
use crate::error::{Result, invalid};
use crate::figure;
use crate::output;
use crate::physics::{Flux, Kinetics, Limiter};
use crate::presets::{Template, preset};
use crate::session::{RunOptions, Simulation};
use crate::view::View;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value, json};
use std::path::Path;
use std::time::Instant;

/// Accept a single number where a list has one entry.
pub fn list<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> std::result::Result<Option<Vec<T>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged, expecting = "expected a number or a list of numbers")]
    enum OneOrMany<T> {
        Many(Vec<T>),
        One(T),
    }
    Ok(Option::<OneOrMany<T>>::deserialize(input)?.map(|v| match v {
        OneOrMany::Many(v) => v,
        OneOrMany::One(v) => vec![v],
    }))
}

/// `true`, `false` or an object of options.
fn amr<'de, D: Deserializer<'de>>(input: D) -> std::result::Result<Option<Amr>, D::Error> {
    match Value::deserialize(input)? {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(Amr::default())),
        options => serde_json::from_value(options).map(Some).map_err(serde::de::Error::custom),
    }
}

/// Files that a run writes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Outputs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_every: Option<u64>,
    /// Prefix of a time series.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_every: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formats: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vtk: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xdmf: Option<String>,
    /// Prefix of a PNG and SVG figure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub figure: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_axis: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_index: Option<usize>,
    /// Logical coordinates of points whose history is recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probes: Option<Vec<Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probes_csv: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Diagnostics {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub riemann: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_face: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ambient_pressure: Option<f64>,
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// One run as described in `spec/case.md`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Case {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub template: Option<Template>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restart: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimension: Option<usize>,
    #[serde(deserialize_with = "list", skip_serializing_if = "Option::is_none")]
    pub cells: Option<Vec<usize>>,
    #[serde(deserialize_with = "list", skip_serializing_if = "Option::is_none")]
    pub lengths: Option<Vec<f64>>,
    #[serde(deserialize_with = "list", skip_serializing_if = "Option::is_none")]
    pub origins: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<Geometry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundaries: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_end: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cfl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limiter: Option<Limiter>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flux: Option<Flux>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reactive: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kinetic_model: Option<Kinetics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixture: Option<String>,
    /// Mixture parameters that replace the catalog values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chemistry: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    #[serde(deserialize_with = "amr", skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<Amr>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_after_steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers: Option<usize>,
    #[serde(skip_serializing_if = "is_default")]
    pub outputs: Outputs,
    #[serde(skip_serializing_if = "is_default")]
    pub diagnostics: Diagnostics,
}

fn face(value: &Value) -> Result<Face> {
    match value {
        Value::String(_) => Ok(Face::new(serde_json::from_value(value.clone())?)),
        _ => Ok(serde_json::from_value(value.clone())?),
    }
}

/// Apply a boundary specification: an object that overrides faces, one
/// type name per axis, or one condition per face.
pub fn apply_boundaries(c: &mut Config, specification: &Value) -> Result<()> {
    match specification {
        Value::Object(faces) => {
            let keys = face_keys(c.dimension);
            for (name, value) in faces {
                match keys.iter().position(|k| k == name) {
                    Some(i) => c.face_boundaries[i] = face(value)?,
                    None => return invalid("Face keys must use logical x_min,x_max,y_min,..."),
                }
            }
        }
        Value::Array(list) => {
            let per_axis = list.len() == c.dimension && list.iter().all(Value::is_string);
            let repeat = if per_axis { 2 } else { 1 };
            let faces = list.iter().flat_map(|v| std::iter::repeat_n(v, repeat));
            c.face_boundaries = faces.map(face).collect::<Result<_>>()?;
        }
        _ => return invalid("Boundaries must be an object or a list"),
    }
    Ok(())
}

impl Case {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::parse(&std::fs::read_to_string(path)?)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let case: Self = serde_json::from_str(text)?;
        case.validate()?;
        Ok(case)
    }

    pub fn validate(&self) -> Result<()> {
        if self.format.as_deref().is_some_and(|f| f != "TORCH case") || self.version.is_some_and(|v| v != 1) {
            return invalid("Unsupported case format or version");
        }
        let sources = [self.preset.is_some(), self.template.is_some(), self.restart.is_some()];
        if sources.iter().filter(|s| **s).count() != 1 {
            return invalid("Give exactly one of preset, template or restart");
        }
        if self.template.is_some() && self.cells.is_none() {
            return invalid("Template cases need cells");
        }
        Ok(())
    }

    /// Configuration of a preset or template case.
    pub fn config(&self) -> Result<Config> {
        let source = self.preset.as_deref().map(preset).transpose()?;
        let counts = self.cells.clone().or(source.map(|p| p.cells.clone())).unwrap_or_default();
        let d = counts.len();
        if !(1..=3).contains(&d) || source.is_some_and(|p| p.dimension != d) {
            return invalid("Cells do not match the dimension of the initial state");
        }
        let lengths = self.lengths.clone().or(source.map(|p| p.lengths.clone())).unwrap_or(vec![1.0; d]);
        let origins = self.origins.clone().unwrap_or(vec![0.0; d]);
        if lengths.len() != d || origins.len() != d {
            return invalid("Give one length and origin per active axis in x,y,z order");
        }
        let mut c = Config::new(self.geometry.unwrap_or_default(), &counts, &lengths, &origins);
        if let Some(p) = source {
            (c.t_end, c.cfl, c.limiter, c.gamma, c.reactive) =
                (p.t_end, p.cfl, p.limiter, p.gamma, p.reactive);
            if !matches!(self.boundaries, Some(Value::Array(_))) {
                apply_boundaries(&mut c, &p.boundaries)?;
            }
        }
        if let Some(specification) = &self.boundaries {
            apply_boundaries(&mut c, specification)?;
        }
        c.t_end = self.t_end.unwrap_or(c.t_end);
        c.cfl = self.cfl.unwrap_or(c.cfl);
        c.gamma = self.gamma.unwrap_or(c.gamma);
        c.limiter = self.limiter.unwrap_or(c.limiter);
        c.flux = self.flux.unwrap_or(c.flux);
        c.reactive = self.reactive.unwrap_or(c.reactive);
        c.kinetic_model = self.kinetic_model.unwrap_or(c.kinetic_model);
        c.max_steps = self.max_steps.unwrap_or(c.max_steps);
        if c.reactive {
            let name = self.mixture.as_deref().or(source.and_then(|p| p.mixture.as_deref()));
            c.chemistry = Some(Chemistry::new(name, &self.chemistry.clone().unwrap_or_default())?);
        } else if self.mixture.is_some() || self.chemistry.as_ref().is_some_and(|c| !c.is_empty()) {
            return invalid("A mixture requires reactive chemistry");
        }
        Ok(c)
    }

    /// Create or restart the session this case describes.
    pub fn build(&self) -> Result<Simulation> {
        self.validate()?;
        if let Some(path) = &self.restart {
            let allowed = Case {
                restart: self.restart.clone(),
                t_end: self.t_end,
                workers: self.workers,
                stop_after_steps: self.stop_after_steps,
                outputs: self.outputs.clone(),
                diagnostics: self.diagnostics.clone(),
                format: self.format.clone(),
                version: self.version,
                ..Case::default()
            };
            if *self != allowed {
                return invalid("A restart keeps its saved configuration; only t_end and workers may change");
            }
            let mut session = Simulation::load(path)?;
            if let Some(t_end) = self.t_end {
                session.extend(t_end)?;
            }
            session.set_workers(self.workers.unwrap_or(1))?;
            return Ok(session);
        }
        let mut c = self.config()?;
        c.validate()?;
        let primitive = match (&self.preset, &self.template) {
            (Some(name), _) => preset(name)?.primitive(&c)?,
            (_, Some(template)) => template.primitive(&c)?,
            _ => unreachable!("validated source"),
        };
        let mut fractions = Simulation::unit_fractions(&c);
        for (q, value) in fractions.iter_mut().zip([self.lambda, self.beta]) {
            q.fill(value.unwrap_or(1.0));
        }
        if let (Some(name), None, Some(q)) = (&self.preset, self.lambda, fractions.first_mut()) {
            *q = preset(name)?.reactant(&c);
        }
        let mut session = Simulation::new(c, &primitive, fractions)?;
        session.set_workers(self.workers.unwrap_or(1))?;
        match &self.adaptive {
            Some(options) => session.to_adaptive(options.clone()),
            None => Ok(session),
        }
    }

    /// Diagnostics of a finished or paused run, as in `spec/case.md`.
    pub fn report(&self, session: &Simulation, wall_time: f64) -> Result<Value> {
        let mut report = json!({
            "format": "TORCH report",
            "version": 1,
            "implementation": "rust",
            "case": self,
            "config": session.config,
            "time": session.time,
            "steps": session.steps,
            "completed": session.completed(),
            "run_id": session.run_id,
            "conservation": conservation_report(session),
            "wall_time_s": wall_time,
        });
        if let Some(tree) = session.tree() {
            report["leaves"] = tree.mesh.len().into();
            report["budget_limited"] = tree.budget_limited.into();
        }
        if self.diagnostics.riemann {
            let [density, velocity, pressure] = riemann_errors(session, self.riemann_preset()?)?;
            report["riemann_errors"] =
                json!({"density": density, "velocity": velocity, "pressure": pressure});
        }
        if let Some(face) = &self.diagnostics.exit_face {
            let ambient = self.diagnostics.ambient_pressure.unwrap_or(101325.0);
            let value = exit_thrust(session, face, ambient)?;
            report["exit_thrust"] = json!({"face": face, "ambient_pressure": ambient, "value": value});
        }
        Ok(report)
    }

    fn riemann_preset(&self) -> Result<&str> {
        match &self.preset {
            Some(name) => Ok(name),
            None => invalid("The Riemann comparison needs a preset"),
        }
    }

    /// Write the final files the case asks for and list them.
    fn write_outputs(&self, session: &Simulation, probes: Option<&Probes>, report: &mut Value) -> Result<()> {
        let o = &self.outputs;
        let mut written = Map::new();
        if let (Some(probes), Some(path)) = (probes, &o.probes_csv) {
            probes.write(Path::new(path))?;
            written.insert("probes_csv".into(), path.clone().into());
        }
        for (kind, path) in [("csv", &o.csv), ("vtk", &o.vtk), ("xdmf", &o.xdmf)] {
            let Some(path) = path else { continue };
            let file = Path::new(path);
            match kind {
                "csv" => output::write_csv(file, session)?,
                "vtk" => output::write_vtk(file, session)?,
                _ => drop(output::write_xdmf(file, session)?),
            }
            written.insert(kind.into(), path.clone().into());
        }
        if let Some(prefix) = &o.figure {
            let view = View {
                field: o.field.clone().unwrap_or("Pressure".into()),
                normal: match o.slice_axis.as_deref() {
                    Some("x") => 0,
                    Some("y") => 1,
                    Some("z") | None => 2,
                    _ => return invalid("slice_axis must be x, y or z"),
                },
                index: o.slice_index,
                ..View::default()
            };
            let riemann = self.diagnostics.riemann.then(|| self.riemann_preset()).transpose()?;
            for suffix in ["svg", "png"] {
                figure::export(Path::new(&format!("{prefix}.{suffix}")), session, &view, riemann)?;
            }
            written.insert("figure".into(), format!("{prefix}.png").into());
        }
        report["outputs"] = Value::Object(written);
        if let Some(path) = &o.report {
            let text = serde_json::to_string_pretty(report)?;
            output::atomic(Path::new(path), |temporary| Ok(std::fs::write(temporary, text)?))?;
            report["outputs"]["report"] = path.clone().into();
        }
        Ok(())
    }

    /// Build, run and report the case; `callback` runs after every step.
    pub fn run(&self, mut callback: impl FnMut(&Simulation)) -> Result<(Simulation, Value)> {
        let mut session = self.build()?;
        let o = &self.outputs;
        let formats = o.formats.clone().unwrap_or(vec!["vtk".into(), "xdmf".into()]);
        let options = RunOptions {
            step_limit: self.stop_after_steps,
            checkpoint: o.checkpoint.as_ref().map(Into::into),
            checkpoint_every: o.checkpoint_every.unwrap_or(0),
            series: o.series.as_ref().map(|prefix| (prefix.into(), formats, o.output_every.unwrap_or(1))),
        };
        let start = Instant::now();
        let detonation = detonation_report(&session);
        let mut probes = o.probes.as_ref().map(|points| Probes::new(&session, points)).transpose()?;
        session.run(&options, |current| {
            if let Some(probes) = &mut probes {
                probes.record(current);
            }
            callback(current);
        })?;
        let mut report = self.report(&session, start.elapsed().as_secs_f64())?;
        if let Some(detonation) = detonation {
            report["detonation"] = serde_json::to_value(detonation)?;
        }
        if let Some(probes) = &probes {
            report["probes"] = probes.report();
        }
        self.write_outputs(&session, probes.as_ref(), &mut report)?;
        Ok((session, report))
    }
}

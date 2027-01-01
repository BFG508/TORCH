//! Reproducible step timings. They depend on the machine and never fail
//! a check.

use crate::chemistry::Chemistry;
use crate::config::{Amr, Config, Geometry};
use crate::error::{Result, invalid};
use crate::presets::cell_centers;
use crate::session::Simulation;
use serde::Serialize;
use std::time::Instant;

/// One benchmark problem with its full and quick cells per axis.
struct Problem {
    dimension: usize,
    geometry: Geometry,
    cells: [usize; 2],
    reactive: bool,
    adaptive: bool,
}

const fn problem(
    dimension: usize,
    geometry: Geometry,
    cells: [usize; 2],
    reactive: bool,
    adaptive: bool,
) -> Problem {
    Problem { dimension, geometry, cells, reactive, adaptive }
}

const PROBLEMS: [Problem; 7] = [
    problem(1, Geometry::Cartesian, [2000, 512], false, false),
    problem(2, Geometry::Cartesian, [200, 96], false, false),
    problem(3, Geometry::Cartesian, [48, 24], false, false),
    problem(3, Geometry::Spherical, [48, 24], false, false),
    problem(3, Geometry::Annular, [32, 16], true, false),
    problem(2, Geometry::Cartesian, [48, 16], false, true),
    problem(3, Geometry::Cartesian, [16, 8], false, true),
];

/// Smooth pressure pulse along x with a uniform drift.
fn session(p: &Problem, n: usize) -> Result<Simulation> {
    let d = p.dimension;
    let curved = p.geometry != Geometry::Cartesian;
    let (lengths, origins) = if curved { ([0.5, 1.0, 1.0], [0.5, 0.3, 0.0]) } else { ([1.0; 3], [0.0; 3]) };
    let mut c = Config::new(p.geometry, &vec![n; d], &lengths[..d], &origins[..d]);
    (c.reactive, c.t_end) = (p.reactive, 10.0);
    c.chemistry = p.reactive.then(|| Chemistry::new(None, &Default::default())).transpose()?;
    let scale = if p.reactive { 1e6 } else { 1.0 };
    let pulse = |x: &[f64; 3]| {
        let position = (x[0] - origins[0]) / lengths[0];
        scale * (1.0 + 0.3 * (-((position - 0.5) / 0.1).powi(2)).exp())
    };
    let mut fields = vec![vec![1.0; c.cells()]];
    fields.resize(d + 1, vec![0.1; c.cells()]);
    fields.push(cell_centers(&c).iter().map(pulse).collect());
    let fractions = Simulation::unit_fractions(&c);
    let session = Simulation::new(c, &fields, fractions)?;
    if !p.adaptive {
        return Ok(session);
    }
    session.to_adaptive(Amr {
        max_level: 1,
        refine_threshold: 0.02,
        coarsen_threshold: 0.005,
        ..Amr::default()
    })
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub dimension: usize,
    pub geometry: Geometry,
    pub cells: usize,
    pub reactive: bool,
    pub adaptive: bool,
    pub workers: usize,
    pub measured_steps: usize,
    /// Median of the samples.
    pub seconds_per_step: f64,
    pub seconds_per_step_samples: Vec<f64>,
    pub cell_updates_per_second: f64,
    pub relative_balance_linf: f64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub suite: &'static str,
    pub implementation: &'static str,
    pub version: &'static str,
    pub platform: String,
    pub results: Vec<Row>,
}

pub fn report(quick: bool, workers: &[usize], steps: usize, repeats: usize) -> Result<Report> {
    if steps < 1 || repeats < 1 {
        return invalid("Steps and repeats must be positive");
    }
    let mut results = vec![];
    for p in &PROBLEMS {
        for &workers in workers {
            let mut template = session(p, p.cells[quick as usize])?;
            template.set_workers(workers)?;
            for _ in 0..2 {
                template.step()?;
            }
            let mut samples = vec![];
            let mut last = template.clone();
            for _ in 0..repeats {
                last = template.clone();
                let start = Instant::now();
                for _ in 0..steps {
                    last.step()?;
                }
                samples.push(start.elapsed().as_secs_f64() / steps as f64);
            }
            let mut sorted = samples.clone();
            sorted.sort_by(f64::total_cmp);
            let seconds = 0.5 * (sorted[(repeats - 1) / 2] + sorted[repeats / 2]);
            let scaled = last
                .balance_residual()
                .into_iter()
                .zip(&last.initial_integral)
                .map(|(r, i)| r.abs() / i.abs().max(1.0));
            results.push(Row {
                dimension: p.dimension,
                geometry: p.geometry,
                cells: last.cells(),
                reactive: p.reactive,
                adaptive: p.adaptive,
                workers,
                measured_steps: steps,
                seconds_per_step: seconds,
                seconds_per_step_samples: samples,
                cell_updates_per_second: last.cells() as f64 / seconds,
                relative_balance_linf: scaled.fold(0.0, f64::max),
            });
        }
    }
    Ok(Report {
        schema_version: 2,
        suite: "TORCH session benchmark",
        implementation: "rust",
        version: env!("CARGO_PKG_VERSION"),
        platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        results,
    })
}

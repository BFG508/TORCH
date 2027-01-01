//! Analytic Euler references independent of the numerical flux kernels.
//!
//! Vortex: Spiegel, Huynh and DeBonis, NASA document 20150018403.
//! Normal shock: NASA Glenn normal-shock relations (NACA Report 1135).
//! Acoustics: a right-running mode of linearized ideal-gas Euler.
//! Detonation: the steady Zeldovich-von Neumann-Doring wave.

use crate::chemistry::Chemistry;
use crate::config::{Amr, Boundary, Config, Face, Geometry};
use crate::detonation::{Profile, znd_profile};
use crate::error::{Result, invalid};
use crate::geometry::indices;
use crate::physics::{Flux, Kinetics, Point, named};
use crate::session::Simulation;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

named!(
    /// Mesh studies with a known solution.
    Study {
        Vortex = "vortex",
        Acoustic = "acoustic",
        Shock = "shock",
        AdaptiveAdvection = "adaptive_advection",
        Detonation = "detonation"
    }
);

const GAMMA: f64 = 1.4;
const ROUNDOFF: f64 = 5e-13;
const DETONATION_LENGTH: f64 = 40.0;
const DETONATION_START: f64 = 15.0;

/// Convert reference primitives without calling the solver.
fn to_conservative(p: &Point) -> Point {
    let kinetic = 0.5 * p[0] * (p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
    [p[0], p[0] * p[1], p[0] * p[2], p[0] * p[3], p[4] / (GAMMA - 1.0) + kinetic]
}

fn to_primitive(u: &Point) -> Point {
    let kinetic = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0];
    [u[0], u[1] / u[0], u[2] / u[0], u[3] / u[0], (GAMMA - 1.0) * (u[4] - kinetic)]
}

/// Normalized cardinal sine, `sin(pi*x) / (pi*x)`.
fn sinc(x: f64) -> f64 {
    (PI * x).sin() / (PI * x)
}

/// Gauss cell average of a translating beta=5 isentropic vortex on a
/// 10x10 domain centered at zero. Two-point quadrature in each varying
/// direction has fourth-order accuracy.
pub fn vortex_average(x: f64, y: f64, h: f64, time: f64, dimension: usize) -> Point {
    let mut out = [0.0; 5];
    let node = h / 12f64.sqrt();
    for (sx, sy) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        let shifted = |v: f64| (v - time + 5.0).rem_euclid(10.0) - 5.0;
        let (xx, yy) = (shifted(x + sx * node), shifted(y + sy * node));
        let radius2 = xx * xx + yy * yy;
        let swirl = 5.0 / TAU * (0.5 * (1.0 - radius2)).exp();
        let temperature = 1.0 - 0.4 * 25.0 / (8.0 * GAMMA * PI * PI) * (1.0 - radius2).exp();
        let rho = temperature.powf(1.0 / 0.4);
        let axial = if dimension == 3 { 0.25 } else { 0.0 };
        let u = to_conservative(&[rho, 1.0 - yy * swirl, 1.0 + xx * swirl, axial, rho.powf(GAMMA)]);
        out.iter_mut().zip(u).for_each(|(o, u)| *o += 0.25 * u);
    }
    out
}

/// Exact cell average of a linear acoustic mode along the diagonal with
/// rho0=p0=1 and velocity 0.2 in every direction. Nonlinear Euler departs
/// from it at O(amplitude^2).
pub fn acoustic_average(diagonal: f64, h: f64, time: f64, dimension: usize) -> Point {
    let d = dimension as f64;
    let phase = TAU * (diagonal - (0.2 * d + (GAMMA * d).sqrt()) * time);
    let wave = 1e-6 * phase.sin() * sinc(h).powi(dimension as i32);
    let sound = (GAMMA / d).sqrt();
    let momentum = |k: usize| if k < dimension { 0.2 + (0.2 + sound) * wave } else { 0.0 };
    let kinetic = 0.5 * d * 0.04;
    let energy = 2.5 + kinetic + (GAMMA / 0.4 + kinetic + d * 0.2 * sound) * wave;
    [1.0 + wave, momentum(0), momentum(1), momentum(2), energy]
}

/// Density, velocity and pressure on both sides of a normal shock.
pub fn normal_shock_states(mach: f64) -> [[f64; 3]; 2] {
    let m2 = mach * mach;
    let density = (GAMMA + 1.0) * m2 / ((GAMMA - 1.0) * m2 + 2.0);
    let pressure = (2.0 * GAMMA * m2 - (GAMMA - 1.0)) / (GAMMA + 1.0);
    let speed = mach * GAMMA.sqrt();
    [[1.0, speed, 1.0], [density, speed / density, pressure]]
}

/// Errors of one mesh.
#[derive(Debug, Clone, Serialize)]
pub struct Record {
    pub case: Study,
    pub dimension: usize,
    pub flux: Flux,
    pub counts: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leaves: Option<usize>,
    pub time: f64,
    pub steps: u64,
    pub density_l1: f64,
    pub balance_linf: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plateau_linf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shock_position_error: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_error: Option<f64>,
}

fn start(
    mut c: Config,
    flux: Flux,
    t_end: f64,
    average: impl Fn(&[usize; 3]) -> Point,
) -> Result<Simulation> {
    (c.flux, c.t_end) = (flux, t_end);
    let d = c.dimension;
    let mut fields = vec![vec![]; d + 2];
    for i in indices(&c.counts_xyz) {
        let p = to_primitive(&average(&i));
        (0..=d).for_each(|v| fields[v].push(p[v]));
        fields[d + 1].push(p[4]);
    }
    Simulation::new(c, &fields, vec![])
}

fn finish(session: &mut Simulation) -> Result<()> {
    while !session.completed() {
        session.step()?;
    }
    Ok(())
}

/// Largest balance residual over the initial integrals.
fn balance(session: &Simulation) -> f64 {
    let residual = session.balance_residual();
    let scaled = residual.iter().zip(&session.initial_integral).map(|(r, i)| r.abs() / i.abs().max(1.0));
    scaled.fold(0.0, f64::max)
}

/// Linear interpolation that holds the end values.
fn interpolate(x: f64, nodes: &[f64], value: impl Fn(usize) -> f64) -> f64 {
    match nodes.partition_point(|node| *node <= x) {
        0 => value(0),
        k if k == nodes.len() => value(k - 1),
        k => value(k - 1) + (value(k) - value(k - 1)) * (x - nodes[k - 1]) / (nodes[k] - nodes[k - 1]),
    }
}

/// Density, velocity, pressure and reactant of the steady detonation.
fn detonation_wave(wave: &Profile, n: usize, time: f64) -> [Vec<f64>; 4] {
    let mut out = [vec![1.0; n], vec![0.0; n], vec![1.0; n], vec![1.0; n]];
    for i in 0..n {
        let x = (i as f64 + 0.5) * DETONATION_LENGTH / n as f64;
        let behind = DETONATION_START + wave.wave.speed * time - x;
        if behind > 0.0 {
            for (v, row) in out.iter_mut().enumerate() {
                row[i] = interpolate(behind, &wave.distance, |k| {
                    wave.primitive[k].get(v).copied().unwrap_or(wave.reactant[k])
                });
            }
        }
    }
    out
}

/// Propagate the ideal detonation and measure its speed.
fn measure_detonation(n: usize, flux: Flux) -> Result<Record> {
    let chemistry = Chemistry::new(Some("ideal"), &Default::default())?;
    let Some(wave) = znd_profile(&chemistry, 1.0, 1.0, Kinetics::Arrhenius) else {
        return invalid("The ideal mixture must detonate");
    };
    let mut c = Config::new(Geometry::Cartesian, &[n], &[DETONATION_LENGTH], &[0.0]);
    (c.flux, c.t_end, c.reactive, c.chemistry) = (flux, 3.0, true, Some(chemistry));
    let [rho, u, p, fraction] = detonation_wave(&wave, n, 0.0);
    let mut session = Simulation::new(c, &[rho, u, p], vec![fraction])?;
    finish(&mut session)?;
    let exact = detonation_wave(&wave, n, session.time);
    let error = session.state.u[0].iter().zip(&exact[0]).map(|(a, b)| (a - b).abs()).sum::<f64>();
    let pressure = &session.primitive()[2];
    let Some(k) = pressure[..n - 1].iter().rposition(|p| *p > 10.0) else {
        return invalid("The detonation died");
    };
    let front = k as f64 + 0.5 + (pressure[k] - 10.0) / (pressure[k] - pressure[k + 1]);
    let speed = (front * DETONATION_LENGTH / n as f64 - DETONATION_START) / session.time;
    Ok(Record {
        case: Study::Detonation,
        dimension: 1,
        flux,
        counts: vec![n],
        leaves: None,
        time: session.time,
        steps: session.steps,
        density_l1: error / n as f64,
        balance_linf: balance(&session),
        plateau_linf: None,
        shock_position_error: None,
        speed: Some(speed),
        speed_error: Some((speed / wave.wave.speed - 1.0).abs()),
    })
}

/// Run one mesh and compare it with its reference.
pub fn measure(case: Study, n: usize, dimension: usize, flux: Flux) -> Result<Record> {
    if case == Study::Detonation {
        if dimension != 1 {
            return invalid("The detonation study is one-dimensional");
        }
        return measure_detonation(n, flux);
    }
    let d = dimension;
    let mut counts = vec![if case == Study::Vortex || case == Study::Acoustic { n } else { 4 }; d];
    counts[0] = n;
    let (mut lengths, mut origins) = (vec![1.0; d], vec![0.0; d]);
    if case == Study::Vortex {
        if d < 2 {
            return invalid("The vortex requires two or three dimensions");
        }
        if d == 3 {
            counts[2] = 4;
        }
        lengths[..2].fill(10.0);
        origins[..2].fill(-5.0);
    }
    let h = lengths[0] / n as f64;
    let mut c = Config::new(Geometry::Cartesian, &counts, &lengths, &origins);
    c.face_boundaries.fill(Face::new(Boundary::Periodic));
    let [upstream, downstream] = normal_shock_states(2.0);
    if case == Study::Shock {
        let mut inlet = vec![0.0; d + 2];
        (inlet[0], inlet[1], inlet[d + 1]) = (upstream[0], upstream[1], upstream[2]);
        c.face_boundaries[0] = Face { primitive: Some(inlet), ..Face::new(Boundary::Inflow) };
        c.face_boundaries[1] = Face { pressure: Some(downstream[2]), ..Face::new(Boundary::PressureOutlet) };
    }
    let x = |i: usize| origins[0] + (i as f64 + 0.5) * h;
    let reference = |i: &[usize; 3], time: f64| match case {
        Study::Vortex => vortex_average(x(i[0]), x(i[1]), h, time, d),
        Study::Acoustic => acoustic_average(i[..d].iter().map(|&i| x(i)).sum(), h, time, d),
        Study::Shock => {
            let s = if i[0] < n / 2 { upstream } else { downstream };
            to_conservative(&[s[0], s[1], 0.0, 0.0, s[2]])
        }
        Study::AdaptiveAdvection => {
            to_conservative(&[1.0 + 0.2 * sinc(h) * (TAU * x(i[0])).sin(), 0.5, 0.0, 0.0, 1.0])
        }
        Study::Detonation => unreachable!("measured on its own"),
    };
    let t_end = [0.5, 0.05, 0.05, 0.1][case as usize];
    let mut session = start(c, flux, t_end, |i| reference(i, 0.0))?;
    let density_l1 = if case == Study::AdaptiveAdvection {
        // An entropy wave crosses a fixed coarse/fine interface.
        session = session.to_adaptive(Amr {
            max_level: 1,
            refine_threshold: 1.0,
            coarsen_threshold: 0.0,
            regrid_every: 10_000,
            ..Amr::default()
        })?;
        let half: Vec<bool> = session.boxes().iter().map(|(a, b)| 0.5 * (a[0] + b[0]) < 0.5).collect();
        session.regrid(Some(&half), false)?;
        finish(&mut session)?;
        let boxes = session.boxes();
        let error = |(i, (a, b)): (usize, &([f64; 3], [f64; 3]))| {
            let phase = TAU * (0.5 * (a[0] + b[0]) - 0.5 * session.time);
            let exact = 1.0 + 0.2 * sinc(b[0] - a[0]) * phase.sin();
            (session.state.u[0][i] - exact).abs() * session.volume(i)
        };
        boxes.iter().enumerate().map(error).sum()
    } else {
        finish(&mut session)?;
        let cells = indices(&counts);
        let error = |(i, index): (usize, &[usize; 3])| {
            (session.state.u[0][i] - reference(index, session.time)[0]).abs()
        };
        cells.iter().enumerate().map(error).sum::<f64>() / cells.len() as f64
    };
    let (mut plateau, mut position) = (None, None);
    if case == Study::Shock {
        let rho = &session.state.u[0];
        let away = |i: usize| !(0.3..=0.7).contains(&x(i % n));
        let exact = |i: usize| if i % n < n / 2 { upstream[0] } else { downstream[0] };
        plateau =
            Some((0..rho.len()).filter(|&i| away(i)).fold(0.0, |m: f64, i| m.max((rho[i] - exact(i)).abs())));
        let jump = |i: usize| (rho[i + 1] - rho[i]).abs();
        let steepest = (0..n - 1).max_by(|&a, &b| jump(a).total_cmp(&jump(b)).then(b.cmp(&a))).unwrap();
        position = Some(((steepest + 1) as f64 / n as f64 - 0.5).abs());
    }
    Ok(Record {
        case,
        dimension,
        flux,
        counts,
        leaves: session.tree().map(|t| t.mesh.len()),
        time: session.time,
        steps: session.steps,
        density_l1,
        balance_linf: balance(&session),
        plateau_linf: plateau,
        shock_position_error: position,
        speed: None,
        speed_error: None,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub case: Study,
    pub dimension: usize,
    pub flux: Flux,
    /// `None` between meshes whose errors are roundoff.
    pub observed_density_orders: Vec<Option<f64>>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub suite: &'static str,
    pub implementation: &'static str,
    pub version: &'static str,
    pub quick: bool,
    pub passed: bool,
    pub checks: Vec<Check>,
    pub results: Vec<Record>,
}

/// Mesh studies of both fluxes, with no timing criteria.
pub fn report(quick: bool) -> Result<Report> {
    use Study::*;
    // Dimensions, full meshes, quick meshes and minimum order.
    type Plan = (Study, &'static [usize], &'static [usize], &'static [usize], f64);
    let studies: [Plan; 5] = [
        (Vortex, &[2, 3], &[24, 48, 96], &[16, 32], 1.0),
        (Acoustic, &[1, 2, 3], &[12, 24, 48], &[8, 16], 1.0),
        (Shock, &[1, 2, 3], &[80, 160, 320], &[40, 80], 0.6),
        (AdaptiveAdvection, &[1, 2, 3], &[16, 32, 64], &[12, 24], 1.7),
        (Detonation, &[1], &[200, 400, 800], &[100, 200], 0.3),
    ];
    let (mut checks, mut results) = (vec![], vec![]);
    for &flux in Flux::ALL {
        for (case, dimensions, full, small, order) in studies {
            for &d in dimensions {
                let meshes = if quick { small } else { full };
                let minimum = if case == Acoustic && d == 1 && !quick { 1.6 } else { order };
                let group = meshes.iter().map(|&n| measure(case, n, d, flux)).collect::<Result<Vec<_>>>()?;
                let orders: Vec<Option<f64>> = group
                    .windows(2)
                    .map(|r| (r[0].density_l1, r[1].density_l1))
                    .map(|(a, b)| (a.min(b) > ROUNDOFF).then(|| (a / b).log2()))
                    .collect();
                let converges = if case == Shock {
                    // The position of a captured shock inside its cells
                    // makes single orders oscillate: require decreasing
                    // errors and the mean order.
                    let orders: Vec<f64> = orders.iter().map(|o| o.unwrap_or(f64::NAN)).collect();
                    orders.iter().all(|o| *o > 0.0)
                        && orders.iter().sum::<f64>() / orders.len() as f64 > minimum
                } else {
                    let enough = |(r, o): (&Record, &Option<f64>)| {
                        r.density_l1 <= ROUNDOFF || o.is_some_and(|o| o > minimum)
                    };
                    group[1..].iter().zip(&orders).all(enough)
                };
                let slowest = if quick { 0.02 } else { 0.01 };
                let timed = group.last().and_then(|r| r.speed_error).is_none_or(|e| e < slowest);
                let sound = timed
                    && group.iter().all(|r| {
                        r.balance_linf < 2e-10
                            && r.plateau_linf.is_none_or(|p| p < 0.03)
                            && r.shock_position_error.is_none_or(|p| p < 2.0 / meshes[0] as f64)
                    });
                checks.push(Check {
                    case,
                    dimension: d,
                    flux,
                    observed_density_orders: orders,
                    passed: converges && sound,
                });
                results.extend(group);
            }
        }
    }
    Ok(Report {
        schema_version: 2,
        suite: "TORCH analytic verification",
        implementation: "rust",
        version: env!("CARGO_PKG_VERSION"),
        quick,
        passed: checks.iter().all(|c| c.passed),
        checks,
        results,
    })
}

//! Exact references, error norms, conservation and exit diagnostics.

use crate::case::Case;
use crate::config::{Config, face_keys};
use crate::error::{Result, invalid};
use crate::geometry::{Corner, map_point};
use crate::mesh::Key;
use crate::output::atomic;
use crate::physics::primitive;
use crate::presets::{cell_centers, preset};
use crate::session::{Grid, Simulation};
use serde::Serialize;
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::Path;

/// Density, velocity and pressure.
pub type Gas = [f64; 3];

/// Solution of an ideal-gas Riemann problem (Toro, chapter 4).
pub struct ExactRiemann {
    left: Gas,
    right: Gas,
    gamma: f64,
    star_pressure: f64,
    star_velocity: f64,
}

fn sound(state: &Gas, gamma: f64) -> f64 {
    (gamma * state[2] / state[0]).sqrt()
}

/// Velocity change across one wave and its pressure derivative.
fn wave(p: f64, state: &Gas, gamma: f64) -> (f64, f64) {
    let [rho, _, p0] = *state;
    let a = sound(state, gamma);
    if p > p0 {
        let scale = 2.0 / ((gamma + 1.0) * rho);
        let shift = (gamma - 1.0) / (gamma + 1.0) * p0;
        let root = (scale / (p + shift)).sqrt();
        ((p - p0) * root, root * (1.0 - 0.5 * (p - p0) / (p + shift)))
    } else {
        let value = 2.0 * a / (gamma - 1.0) * ((p / p0).powf((gamma - 1.0) / (2.0 * gamma)) - 1.0);
        (value, (p / p0).powf(-(gamma + 1.0) / (2.0 * gamma)) / (rho * a))
    }
}

impl ExactRiemann {
    /// Fails for states that open a vacuum.
    pub fn new(left: Gas, right: Gas, gamma: f64) -> Result<Self> {
        let finite = left.iter().chain(&right).all(|v| v.is_finite());
        if !finite
            || !gamma.is_finite()
            || gamma <= 1.0
            || [left[0], left[2], right[0], right[2]].iter().any(|v| *v <= 0.0)
        {
            return invalid("Require physical Riemann states and gamma > 1");
        }
        let (a_l, a_r) = (sound(&left, gamma), sound(&right, gamma));
        let jump = right[1] - left[1];
        if jump >= 2.0 * (a_l + a_r) / (gamma - 1.0) {
            return invalid("Vacuum-generating Riemann states are not supported");
        }
        let linear = 0.5 * (left[2] + right[2]) - 0.125 * jump * (left[0] + right[0]) * (a_l + a_r);
        let mut p = linear.max(1e-8);
        for _ in 0..100 {
            let ((f_l, d_l), (f_r, d_r)) = (wave(p, &left, gamma), wave(p, &right, gamma));
            let next = (p - (f_l + f_r + jump) / (d_l + d_r)).max(1e-10);
            let change = (next - p).abs() / (0.5 * (next + p));
            p = next;
            if change < 1e-12 {
                let velocity =
                    0.5 * (left[1] + right[1] + wave(p, &right, gamma).0 - wave(p, &left, gamma).0);
                return Ok(Self { left, right, gamma, star_pressure: p, star_velocity: velocity });
            }
        }
        invalid("Exact Riemann pressure iteration did not converge")
    }

    /// State on the ray `speed = (x - x0) / t`.
    pub fn sample(&self, speed: f64) -> Gas {
        // The right side is the mirror image of the left one.
        let right = speed >= self.star_velocity;
        let (sign, side) = if right { (-1.0, &self.right) } else { (1.0, &self.left) };
        let (g, p) = (self.gamma, self.star_pressure);
        let [rho, u, p0] = [side[0], sign * side[1], side[2]];
        let (s, star) = (sign * speed, sign * self.star_velocity);
        let a = sound(side, g);
        let ratio = p / p0;
        let state = if ratio > 1.0 {
            let shock = u - a * ((g + 1.0) / (2.0 * g) * ratio + (g - 1.0) / (2.0 * g)).sqrt();
            let c = (g - 1.0) / (g + 1.0);
            if s < shock { [rho, u, p0] } else { [rho * (ratio + c) / (1.0 + c * ratio), star, p] }
        } else {
            let tail = star - a * ratio.powf((g - 1.0) / (2.0 * g));
            if s < u - a {
                [rho, u, p0]
            } else if s <= tail {
                let fan = 2.0 / (g + 1.0) * (a + 0.5 * (g - 1.0) * (u - s));
                let velocity = 2.0 / (g + 1.0) * (a + 0.5 * (g - 1.0) * u + s);
                let relative = fan / a;
                [rho * relative.powf(2.0 / (g - 1.0)), velocity, p0 * relative.powf(2.0 * g / (g - 1.0))]
            } else {
                [rho * ratio.powf(1.0 / g), star, p]
            }
        };
        [state[0], sign * state[1], state[2]]
    }
}

/// Discrete norms of an error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Norms {
    pub l1: f64,
    pub l2: f64,
    pub linf: f64,
}

pub fn error_norms(numerical: &[f64], exact: &[f64]) -> Norms {
    let n = numerical.len() as f64;
    let (mut l1, mut l2, mut linf) = (0.0, 0.0, 0.0f64);
    for (a, b) in numerical.iter().zip(exact) {
        let e = (a - b).abs();
        l1 += e / n;
        l2 += e * e / n;
        linf = linf.max(e);
    }
    Norms { l1, l2: l2.sqrt(), linf }
}

/// Exact solution of a 1D Riemann preset at `points`, for an inert
/// uniform session whose waves have not reached the boundaries.
pub fn riemann_reference(session: &Simulation, name: &str, points: &[f64]) -> Result<Vec<Gas>> {
    let c = &session.config;
    if c.dimension != 1 || c.reactive || session.tree().is_some() {
        return invalid("Exact Riemann references need inert 1D sessions");
    }
    let (left, right, interface) = preset(name)?.riemann_states()?;
    let x0 = c.origins_xyz[0] + interface * c.lengths_xyz[0];
    if session.time == 0.0 {
        return Ok(points.iter().map(|&x| if x <= x0 { left } else { right }).collect());
    }
    let exact = ExactRiemann::new(left, right, c.gamma)?;
    Ok(points.iter().map(|x| exact.sample((x - x0) / session.time)).collect())
}

/// Norms of density, velocity and pressure against the exact solution.
pub fn riemann_errors(session: &Simulation, name: &str) -> Result<[Norms; 3]> {
    let x: Vec<f64> = cell_centers(&session.config).iter().map(|x| x[0]).collect();
    let exact = riemann_reference(session, name, &x)?;
    let p = session.primitive();
    Ok(std::array::from_fn(|k| error_norms(&p[k], &exact.iter().map(|e| e[k]).collect::<Vec<_>>())))
}

/// Density errors and observed orders of a case on several meshes.
pub fn convergence_study(case: &Case, cells: &[usize]) -> Result<Value> {
    let Some(name) = &case.preset else {
        return invalid("A convergence study needs a 1D Riemann preset");
    };
    let mut rows = vec![];
    let mut previous: Option<(usize, f64)> = None;
    for &n in cells {
        let mut session = Case { cells: Some(vec![n]), ..case.clone() }.build()?;
        while !session.completed() {
            session.step()?;
        }
        let [density, ..] = riemann_errors(&session, name)?;
        let order = previous.map(|(m, e)| (e / density.l1).ln() / (n as f64 / m as f64).ln());
        rows.push(json!({
            "cells": n, "steps": session.steps, "l1": density.l1, "l2": density.l2,
            "linf": density.linf, "observed_order_l1": order,
        }));
        previous = Some((n, density.l1));
    }
    Ok(json!({"preset": name, "results": rows}))
}

/// Integrated totals and balance residuals of a session.
pub fn conservation_report(session: &Simulation) -> Value {
    let (initial, current, residual) =
        (&session.initial_integral, session.integral(), session.balance_residual());
    let momentum = ["momentum_x", "momentum_y", "momentum_z"];
    let names: Vec<&str> = std::iter::once("mass")
        .chain(momentum)
        .take(session.config.dimension + 1)
        .chain(["energy"])
        .collect();
    let scale = initial[0].abs().max(1e-300);
    json!({
        "time": session.time,
        "steps": session.steps,
        "components": names,
        "initial": initial,
        "current": current,
        "outward_flux": session.boundary_integral,
        "sources": session.source_integral,
        "residual": residual,
        "mass_change_relative": (current[0] - initial[0]) / scale,
        "mass_residual_relative": residual[0] / scale,
    })
}

/// Momentum thrust `(rho*u_n^2 + p - p_ambient) * area` through a face of
/// a uniform session, from the cells next to it. Per unit depth in 2D and
/// per unit area in 1D.
pub fn exit_thrust(session: &Simulation, face: &str, ambient_pressure: f64) -> Result<f64> {
    let Grid::Uniform(metrics) = &session.grid else {
        return invalid("Exit thrust needs a uniform session");
    };
    if !ambient_pressure.is_finite() || ambient_pressure < 0.0 {
        return invalid("Ambient pressure must be finite and nonnegative");
    }
    let c = &session.config;
    let keys = face_keys(c.dimension);
    let Some(position) = keys.iter().position(|k| k == face) else {
        return invalid(format!("Face must be one of {}", keys.join(", ")));
    };
    let (direction, high) = (position / 2, position % 2 == 1);
    let n = c.counts_xyz[direction];
    let stride: usize = c.counts_xyz[..direction].iter().product();
    let p = session.primitive();
    let layer = if high { n - 1 } else { 0 };
    let mut total = 0.0;
    for plane in 0..session.cells() / (stride * n) {
        for i in 0..stride {
            let cell = (plane * n + layer) * stride + i;
            let face = (plane * (n + 1) + layer + high as usize) * stride + i;
            let force =
                p[0][cell] * p[direction + 1][cell].powi(2) + p[c.dimension + 1][cell] - ambient_pressure;
            total += force * metrics.areas[direction].get(face);
        }
    }
    Ok(total)
}

/// Time histories of the cells that contain fixed points.
///
/// A wave arrives when the pressure first reaches twice its initial value;
/// the time is interpolated between steps.
pub struct Probes {
    config: Config,
    points: Vec<Corner>,
    /// Time and, for every point, the primitive state and fractions.
    rows: Vec<(f64, Vec<Vec<f64>>)>,
    arrival: Vec<Option<f64>>,
}

impl Probes {
    /// `points` are logical coordinates in x,y,z order.
    pub fn new(session: &Simulation, points: &[Vec<f64>]) -> Result<Self> {
        let c = &session.config;
        let inside = |p: &Vec<f64>| {
            p.len() == c.dimension
                && p.iter()
                    .enumerate()
                    .all(|(k, x)| (c.origins_xyz[k]..c.origins_xyz[k] + c.lengths_xyz[k]).contains(x))
        };
        if points.is_empty() || !points.iter().all(inside) {
            return invalid("Probes need one point inside the domain each");
        }
        let corner = |p: &Vec<f64>| std::array::from_fn(|k| p.get(k).copied().unwrap_or(0.0));
        let mut probes = Self {
            config: c.clone(),
            points: points.iter().map(corner).collect(),
            rows: vec![],
            arrival: vec![None; points.len()],
        };
        probes.record(session);
        Ok(probes)
    }

    fn cell(&self, session: &Simulation, point: &Corner) -> usize {
        let c = &self.config;
        let d = c.dimension;
        let place = |k: usize| (point[k] - c.origins_xyz[k]) / c.lengths_xyz[k] * c.counts_xyz[k] as f64;
        match session.tree() {
            None => (0..d)
                .rev()
                .fold(0, |index, k| index * c.counts_xyz[k] + (place(k) as usize).min(c.counts_xyz[k] - 1)),
            Some(tree) => (0..=c.amr.as_ref().map_or(0, |a| a.max_level))
                .find_map(|level| {
                    let scale = f64::from(1u32 << level);
                    let index = std::array::from_fn(|k| if k < d { (place(k) * scale) as i64 } else { 0 });
                    tree.mesh.find(&Key { level: level as _, index })
                })
                .expect("leaves cover the domain"),
        }
    }

    /// Store the current state at every point.
    pub fn record(&mut self, session: &Simulation) {
        let d = self.config.dimension;
        let values = |point: &Corner| {
            let i = self.cell(session, point);
            let p = primitive(&session.state.point(i), self.config.gas_gamma(session.state.mix(i)[0]));
            let mut row = p[..=d].to_vec();
            row.push(p[4]);
            row.extend(session.state.q.iter().map(|q| q[i]));
            row
        };
        let row: Vec<_> = self.points.iter().map(values).collect();
        if let (Some(first), Some((time, last))) = (self.rows.first(), self.rows.last()) {
            for (k, arrival) in self.arrival.iter_mut().enumerate() {
                let (level, before, now) = (2.0 * first.1[k][d + 1], last[k][d + 1], row[k][d + 1]);
                if arrival.is_none() && now >= level {
                    *arrival = Some(time + (session.time - time) * (level - before) / (now - before));
                }
            }
        }
        self.rows.push((session.time, row));
    }

    /// Peak pressures, arrivals and speeds between the points.
    pub fn report(&self) -> Value {
        let d = self.config.dimension;
        let peak = |k: usize| self.rows.iter().fold(0.0f64, |m, (_, v)| m.max(v[k][d + 1]));
        let speed = |k: usize| -> Option<f64> {
            let time = (self.arrival[k + 1]? - self.arrival[k]?).abs();
            let place =
                |k: usize| if d == 1 { self.points[k] } else { map_point(&self.config, self.points[k]) };
            let (a, b) = (place(k), place(k + 1));
            let distance = (0..3).map(|i| (b[i] - a[i]).powi(2)).sum::<f64>().sqrt();
            (time > 0.0).then_some(distance / time)
        };
        let count = self.points.len();
        json!({
            "points": self.points.iter().map(|p| &p[..d]).collect::<Vec<_>>(),
            "peak_pressure": (0..count).map(peak).collect::<Vec<_>>(),
            "arrival_time": self.arrival,
            "wave_speed": (0..count - 1).map(speed).collect::<Vec<_>>(),
        })
    }

    /// CSV with one row per step and point.
    pub fn write(&self, path: &Path) -> Result<()> {
        let mut names = vec!["time".to_string(), "probe".into(), "rho".into()];
        names.extend(self.config.coordinates().iter().map(|a| format!("u_{a}")));
        names.extend(["p", "lambda", "beta"].iter().take(1 + self.config.fractions()).map(|s| s.to_string()));
        let mut text = names.join(",") + "\n";
        for (time, points) in &self.rows {
            for (k, values) in points.iter().enumerate() {
                let _ = write!(text, "{time},{k}");
                for value in values {
                    let _ = write!(text, ",{value}");
                }
                text.push('\n');
            }
        }
        atomic(path, |temporary| Ok(std::fs::write(temporary, text)?))
    }
}

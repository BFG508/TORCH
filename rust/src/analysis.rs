//! Exact references, error norms, conservation and exit diagnostics.

use crate::case::Case;
use crate::config::face_keys;
use crate::error::{Result, invalid};
use crate::presets::{cell_centers, preset};
use crate::session::{Grid, Simulation};
use serde::Serialize;
use serde_json::{Value, json};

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

//! Conservative states and the time integrator shared by both meshes.

use crate::config::Config;
use crate::error::{Error, Result};
use crate::exec::Exec;
use crate::physics::{Mix, Point, physical, react, reaction_speed};

/// Conservative components and transported fractions, one array each.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub u: Vec<Vec<f64>>,
    pub q: Vec<Vec<f64>>,
}

/// Rates of a state, its outward boundary flux and integrated source.
pub struct Rates {
    pub u: Vec<Vec<f64>>,
    pub q: Vec<Vec<f64>>,
    pub boundary: Vec<f64>,
    pub source: Vec<f64>,
}

impl Rates {
    pub fn zero(nv: usize, nq: usize, n: usize) -> Self {
        Self {
            u: vec![vec![0.0; n]; nv],
            q: vec![vec![0.0; n]; nq],
            boundary: vec![0.0; nv],
            source: vec![0.0; nv],
        }
    }
}

impl State {
    pub fn cells(&self) -> usize {
        self.u[0].len()
    }

    #[inline(always)]
    pub fn point(&self, i: usize) -> Point {
        let d = self.u.len() - 2;
        let mut p = [0.0; 5];
        for (v, x) in p.iter_mut().enumerate().take(d + 1) {
            *x = self.u[v][i];
        }
        p[4] = self.u[d + 1][i];
        p
    }

    #[inline(always)]
    pub fn mix(&self, i: usize) -> Mix {
        let get = |k: usize| self.q.get(k).map_or(0.0, |q| q[i]);
        [get(0), get(1)]
    }

    pub fn physical(&self) -> bool {
        (0..self.cells()).all(|i| physical(&self.point(i)))
    }

    /// Largest step that keeps every fraction change below `reaction_cfl`.
    pub fn reaction_step(&self, c: &Config, exec: &Exec) -> f64 {
        let Some(gas) = c.chemistry.as_ref().filter(|gas| gas.reaction_cfl > 0.0) else {
            return f64::INFINITY;
        };
        let speed = |i: usize| reaction_speed(gas, &self.point(i), self.mix(i), c.kinetic_model);
        gas.reaction_cfl / exec.collect(self.cells(), speed).into_iter().fold(0.0, f64::max)
    }

    /// Advance the chemistry of every cell; returns the released energy
    /// density per cell.
    pub fn react(&mut self, c: &Config, dt: f64, exec: &Exec) -> Vec<f64> {
        let gas = c.chemistry.as_ref().expect("validated reactive run");
        let result =
            exec.collect(self.cells(), |i| react(gas, &self.point(i), self.mix(i), dt, c.kinetic_model));
        let energy = self.u.last_mut().unwrap();
        for (i, (released, mix)) in result.iter().enumerate() {
            energy[i] += released;
            for (q, m) in self.q.iter_mut().zip(mix) {
                q[i] = *m;
            }
        }
        result.into_iter().map(|r| r.0).collect()
    }
}

/// `rho*q` after a stage, divided by the new density and clipped, or an
/// error when the fractions leave `[0, 1]` by more than roundoff.
fn fractions(rho: &[f64], conserved: impl Fn(usize, usize) -> f64, count: usize) -> Result<Vec<Vec<f64>>> {
    let species = |k: usize| {
        let value = |(i, r): (usize, &f64)| {
            let q = conserved(k, i) / r;
            if (-1e-12..=1.0 + 1e-12).contains(&q) { Ok(q.clamp(0.0, 1.0)) } else { Err(Error::Positivity) }
        };
        rho.iter().enumerate().map(value).collect()
    };
    (0..count).map(species).collect()
}

/// SSPRK2 step with a first-order fallback on lost positivity.
/// `rates(state, first_order)` is the spatial operator of either mesh.
pub fn ssprk2(
    rates: impl Fn(&State, bool) -> Result<Rates>,
    state: &State,
    dt: f64,
) -> Result<(State, Vec<f64>, Vec<f64>)> {
    let nq = state.q.len();
    let attempt = |first_order: bool| -> Result<(State, Vec<f64>, Vec<f64>)> {
        let Rates { mut u, q, boundary: b1, source: s1 } = rates(state, first_order)?;
        for (k, old) in u.iter_mut().zip(&state.u) {
            k.iter_mut().zip(old).for_each(|(k, old)| *k = old + dt * *k);
        }
        let mut stage = State { u, q: vec![] };
        if !stage.physical() {
            return Err(Error::Positivity);
        }
        stage.q = fractions(&stage.u[0], |k, i| state.u[0][i] * state.q[k][i] + dt * q[k][i], nq)?;
        let Rates { mut u, q, boundary: b2, source: s2 } = rates(&stage, first_order)?;
        for ((k, old), mid) in u.iter_mut().zip(&state.u).zip(&stage.u) {
            k.iter_mut().zip(old).zip(mid).for_each(|((k, old), mid)| *k = 0.5 * (old + mid + dt * *k));
        }
        let mut end = State { u, q: vec![] };
        if !end.physical() {
            return Err(Error::Positivity);
        }
        let conserved = |k: usize, i: usize| {
            0.5 * (state.u[0][i] * state.q[k][i] + stage.u[0][i] * stage.q[k][i] + dt * q[k][i])
        };
        end.q = fractions(&end.u[0], conserved, nq)?;
        let mean = |a: Vec<f64>, b: Vec<f64>| a.iter().zip(b).map(|(a, b)| 0.5 * dt * (a + b)).collect();
        Ok((end, mean(b1, b2), mean(s1, s2)))
    };
    match attempt(false) {
        Err(Error::Positivity) => attempt(true),
        result => result,
    }
}

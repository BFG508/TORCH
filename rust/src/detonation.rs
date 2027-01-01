//! Ideal detonations of a mixture: Chapman-Jouguet and ZND solutions.

use crate::chemistry::Chemistry;
use crate::config::Geometry;
use crate::physics::Kinetics;
use crate::session::Simulation;
use serde::Serialize;

const HALVING_POINTS: usize = 400;
const HALVINGS: usize = 10;

/// Steady sonic detonation into gas at rest: speed, burned state and
/// shocked (von Neumann) state.
#[derive(Debug, Clone, Serialize)]
pub struct Detonation {
    pub speed: f64,
    pub initial_pressure: f64,
    pub initial_temperature: f64,
    pub initial_density: f64,
    pub pressure: f64,
    pub density: f64,
    pub temperature: f64,
    pub shocked_pressure: f64,
    pub shocked_density: f64,
    pub shocked_temperature: f64,
}

/// `None` when the gas supports no detonation.
pub fn chapman_jouguet(c: &Chemistry, pressure: f64, temperature: f64) -> Option<Detonation> {
    let (g1, g2) = (c.gamma(1.0), c.gamma(0.0));
    let a = c.gas_constant(1.0) * temperature;
    let rho = pressure / a;
    let enthalpy = g1 / (g1 - 1.0) * a + c.heat_release;
    let b = (g2 * g2 - 1.0) * enthalpy - g2 * g2 * a;
    let discriminant = b * b - (g2 * a).powi(2);
    if b <= 0.0 || discriminant <= 0.0 {
        return None;
    }
    let square = b + discriminant.sqrt();
    if square <= g1 * a {
        return None;
    }
    let speed = square.sqrt();
    let burned = (pressure + rho * square) / (1.0 + g2);
    let velocity = g2 * burned / (rho * speed);
    let density = rho * speed / velocity;
    let mach = square / (g1 * a);
    let shocked = pressure * (1.0 + 2.0 * g1 / (g1 + 1.0) * (mach - 1.0));
    let ratio = (g1 + 1.0) * mach / ((g1 - 1.0) * mach + 2.0);
    Some(Detonation {
        speed,
        initial_pressure: pressure,
        initial_temperature: temperature,
        initial_density: rho,
        pressure: burned,
        density,
        temperature: burned / density / c.gas_constant(0.0),
        shocked_pressure: shocked,
        shocked_density: rho * ratio,
        shocked_temperature: shocked / (rho * ratio) / c.gas_constant(1.0),
    })
}

/// Steady reaction zone behind the Chapman-Jouguet shock.
#[derive(Debug, Clone)]
pub struct Profile {
    pub wave: Detonation,
    pub half_reaction_length: f64,
    /// Distance from the shock.
    pub distance: Vec<f64>,
    pub reactant: Vec<f64>,
    pub induction: Vec<f64>,
    /// Laboratory-frame `[rho, u, p]`.
    pub primitive: Vec<[f64; 3]>,
}

pub fn znd_profile(c: &Chemistry, pressure: f64, temperature: f64, model: Kinetics) -> Option<Profile> {
    let wave = chapman_jouguet(c, pressure, temperature)?;
    let (speed, rho) = (wave.speed, wave.initial_density);
    let flux = rho * speed;
    let total = pressure + flux * speed;
    let g1 = c.gamma(1.0);
    let energy = g1 / (g1 - 1.0) * pressure / rho + c.heat_release + 0.5 * speed * speed;
    let step = 2f64.ln() / HALVING_POINTS as f64;
    let znd = model == Kinetics::Znd;
    let n = HALVINGS * HALVING_POINTS + 1;
    let (mut reactant, mut primitive, mut weights) =
        (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1), Vec::with_capacity(n));
    let mut start = 0.0;
    for j in 0..n {
        let fraction = (-step * j as f64).exp();
        let g = c.gamma(fraction);
        let ratio = g / (g - 1.0);
        let b = ratio * total / flux;
        let root = b * b - 4.0 * (ratio - 0.5) * (energy - fraction * c.heat_release);
        if root < -1e-9 * b * b {
            return None;
        }
        let velocity = (b - root.max(0.0).sqrt()) / (2.0 * (ratio - 0.5));
        let p = total - flux * velocity;
        let density = flux / velocity;
        let mut rate = c.rate(p / (density * c.gas_constant(fraction)), p);
        if znd {
            if j == 0 {
                start = velocity / rate;
            }
            rate *= c.exothermic_factor;
        }
        reactant.push(fraction);
        primitive.push([density, speed - velocity, p]);
        weights.push(velocity / rate);
    }
    let mut sum = 0.0;
    let mut distance = vec![start];
    for w in weights.windows(2) {
        sum += 0.5 * (w[1] + w[0]);
        distance.push(start + step * sum);
    }
    let half_reaction_length = distance[HALVING_POINTS];
    let mut induction = vec![0.0; n];
    if znd {
        distance.insert(0, 0.0);
        reactant.insert(0, 1.0);
        induction.insert(0, 1.0);
        primitive.insert(0, primitive[0]);
    }
    Some(Profile { wave, half_reaction_length, distance, reactant, induction, primitive })
}

/// Ideal detonation of the gas in a session and the cells that resolve it.
#[derive(Debug, Clone, Serialize)]
pub struct DetonationReport {
    #[serde(flatten)]
    pub wave: Detonation,
    pub half_reaction_length: f64,
    pub cells_per_half_reaction: f64,
}

/// Ideal detonation of the coldest unburned gas in a session.
pub fn detonation_report(session: &Simulation) -> Option<DetonationReport> {
    let c = &session.config;
    let chemistry = c.chemistry.as_ref()?;
    let primitive = session.primitive();
    let (rho, pressure, fraction) = (&primitive[0], primitive.last()?, &session.state.q[0]);
    let kelvin = |i: usize| pressure[i] / (rho[i] * chemistry.gas_constant(fraction[i]));
    let fresh = (0..rho.len()).filter(|&i| fraction[i] >= 0.5);
    let cell = fresh.min_by(|&i, &j| kelvin(i).total_cmp(&kelvin(j)))?;
    let profile = znd_profile(chemistry, pressure[cell], kelvin(cell), c.kinetic_model)?;
    let angular = |k: usize| match c.geometry {
        Geometry::Cartesian => false,
        Geometry::Cylindrical => c.dimension == 3 && k == 1,
        Geometry::Annular => k == 1,
        Geometry::Spherical => k > 0,
    };
    let widths = (0..c.dimension).filter(|&k| !angular(k)).map(|k| c.lengths_xyz[k] / c.counts_xyz[k] as f64);
    let refinement = c.amr.as_ref().map_or(1.0, |a| f64::from(1u32 << a.max_level));
    let width = widths.fold(0.0, f64::max) / refinement;
    Some(DetonationReport {
        wave: profile.wave,
        half_reaction_length: profile.half_reaction_length,
        cells_per_half_reaction: profile.half_reaction_length / width,
    })
}

//! Thermodynamics, point states and the reduced H2/O2 kinetics, in SI.
//!
//! Point functions use a fixed `[rho, a_1, a_2, a_3, last]` layout: the
//! middle entries are velocities or momenta (zero on unused axes) and the
//! last one is the pressure or the total energy.

use serde::{Deserialize, Serialize};

/// Primitive or conservative state of one cell or face side.
pub type Point = [f64; 5];
/// Reactant and induction fractions; unused entries stay at zero.
pub type Mix = [f64; 2];

pub const FLOOR: f64 = 1e-12;
const UNIVERSAL_GAS_CONSTANT: f64 = 8314.46; // J/(kmol K)
const ARRHENIUS_GAS_CONSTANT: f64 = 8.314; // J/(mol K)
const HEAT_RELEASE: f64 = 1.41584e8; // J/kg of reactant
const ACTIVATION_ENERGY: f64 = 17.15 * 4184.0; // J/mol
const PRE_EXPONENTIAL: f64 = 1.76e5; // 1/s
const ZND_EXOTHERMIC_FACTOR: f64 = 5.0;

/// Define an enum whose variants have fixed names in files and menus.
macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($variant:ident = $text:literal),+ }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
        pub enum $name {
            #[default]
            $(#[serde(rename = $text)] $variant),+
        }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            pub fn name(self) -> &'static str {
                match self { $($name::$variant => $text),+ }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }

        impl std::str::FromStr for $name {
            type Err = String;
            fn from_str(text: &str) -> std::result::Result<Self, String> {
                Self::ALL.iter().copied().find(|v| v.name() == text).ok_or_else(|| {
                    let names: Vec<_> = Self::ALL.iter().map(|v| v.name()).collect();
                    format!("{text:?} is not one of {}", names.join(", "))
                })
            }
        }
    };
}
pub(crate) use named;

named!(
    /// Slope limiter of the MUSCL reconstruction.
    Limiter { VanLeer = "VanLeer", Albada = "Albada", Minbee = "MINBEE", Superbee = "Superbee", Unos = "Unos" }
);
named!(
    /// Approximate Riemann solver of the face fluxes.
    Flux { Hllc = "hllc", Rusanov = "rusanov" }
);
named!(
    /// Reduced reaction model.
    Kinetics { Arrhenius = "arrhenius", Znd = "znd" }
);

/// Composition-dependent heat-capacity ratio.
#[inline(always)]
pub fn mixture_gamma(fraction: f64) -> f64 {
    (4.5 - fraction) / (3.5 - fraction)
}

/// Mixture molar mass [kg/kmol] of the 2H2+O2 reactant and H2O.
fn molar_mass(fraction: f64) -> f64 {
    fraction * (2.0 / 3.0) * 2.016 + fraction * (1.0 / 3.0) * 32.0 + (1.0 - fraction) * 18.016
}

#[inline(always)]
pub fn kinetic_energy(u: &Point) -> f64 {
    0.5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0]
}

#[inline(always)]
pub fn primitive(u: &Point, gamma: f64) -> Point {
    let p = (gamma - 1.0) * (u[4] - kinetic_energy(u));
    [u[0], u[1] / u[0], u[2] / u[0], u[3] / u[0], p]
}

#[inline(always)]
pub fn conservative(p: &Point, gamma: f64) -> Point {
    let square = p[1] * p[1] + p[2] * p[2] + p[3] * p[3];
    let energy = p[4] / (gamma - 1.0) + 0.5 * p[0] * square;
    [p[0], p[0] * p[1], p[0] * p[2], p[0] * p[3], energy]
}

/// Finite with positive density and internal energy.
#[inline(always)]
pub fn physical(u: &Point) -> bool {
    u[0] > FLOOR && u[4] - kinetic_energy(u) > FLOOR && u.iter().all(|v| v.is_finite())
}

fn reaction_rate(fraction: f64, rho: f64, internal: f64) -> f64 {
    let pressure = ((mixture_gamma(fraction) - 1.0) * internal).max(FLOOR);
    let kelvin = (pressure * molar_mass(fraction) / (rho.max(FLOOR) * UNIVERSAL_GAS_CONSTANT)).max(FLOOR);
    PRE_EXPONENTIAL * (-ACTIVATION_ENERGY / (ARRHENIUS_GAS_CONSTANT * kelvin)).exp()
}

/// Advance the chemistry of one cell over `dt` with an exponential
/// midpoint rule. Returns the released energy density and the new mixture.
///
/// Arrhenius depletes the reactant at the reaction rate. The reduced ZND
/// model first consumes the induction fraction at that rate and then
/// releases heat five times faster.
pub fn react(u: &Point, mix: Mix, dt: f64, model: Kinetics) -> (f64, Mix) {
    let rho = u[0];
    let internal = u[4] - kinetic_energy(u);
    let advance = |rate: f64, duration: f64| -> Mix {
        match model {
            Kinetics::Arrhenius => [mix[0] * (-rate * duration).exp(), mix[1]],
            Kinetics::Znd => {
                let active = (duration - mix[1] / rate.max(1e-300)).max(0.0);
                let fraction = mix[0] * (-ZND_EXOTHERMIC_FACTOR * rate * active).exp();
                [fraction, (mix[1] - rate * duration).clamp(0.0, 1.0)]
            }
        }
    };
    let released = |fraction: f64| HEAT_RELEASE * rho * (mix[0] - fraction);
    let middle = advance(reaction_rate(mix[0], rho, internal), 0.5 * dt)[0];
    let end = advance(reaction_rate(middle, rho, internal + released(middle)), dt);
    (released(end[0]), end)
}

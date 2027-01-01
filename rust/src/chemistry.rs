//! Parameters of reduced thermodynamics and kinetics for gas mixtures.
//!
//! A [`Chemistry`] describes one premixed gas that burns from a reactant
//! to a product. The catalog is a copy of `spec/mixtures.json`, and every
//! parameter can be overridden, so other gases need no code changes.

use crate::error::{Result, invalid};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::LazyLock;

pub const GAS_CONSTANT: f64 = 8.314462618; // J/(mol K)
pub const DEFAULT_MIXTURE: &str = "h2_o2";

/// Parameters of one reacting gas, in SI with molar masses in kg/kmol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chemistry {
    /// Catalog name, `custom` or `legacy`.
    pub mixture: String,
    /// Effective heat release per kilogram of mixture.
    pub heat_release: f64,
    pub gamma_reactant: f64,
    pub gamma_product: f64,
    pub molar_mass_reactant: f64,
    pub molar_mass_product: f64,
    pub pre_exponential: f64,
    pub activation_energy: f64,
    pub pressure_exponent: f64,
    pub reference_pressure: f64,
    /// Heat-release rate over induction rate of the two-step model.
    pub exothermic_factor: f64,
    /// Largest fraction change per step; zero leaves the step free.
    #[serde(default)]
    pub reaction_cfl: f64,
}

/// Equilibrium detonation that a catalog mixture reproduces.
#[derive(Debug, Deserialize)]
pub struct Reference {
    pub speed: f64,
    pub pressure: f64,
    pub temperature: f64,
}

#[derive(Debug, Deserialize)]
pub struct Mixture {
    pub id: String,
    pub title: String,
    chemistry: Map<String, Value>,
    pub reference: Reference,
}

static CATALOG: LazyLock<Vec<Mixture>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Catalog {
        mixtures: Vec<Mixture>,
    }
    serde_json::from_str::<Catalog>(include_str!("mixtures.json")).expect("valid embedded catalog").mixtures
});

pub fn mixtures() -> &'static [Mixture] {
    &CATALOG
}

impl Chemistry {
    /// A catalog mixture with changed values.
    pub fn new(mixture: Option<&str>, overrides: &Map<String, Value>) -> Result<Self> {
        let name = mixture.unwrap_or(DEFAULT_MIXTURE);
        let Some(entry) = mixtures().iter().find(|m| m.id == name) else {
            return invalid(format!("Unknown mixture '{name}'"));
        };
        let mut values = entry.chemistry.clone();
        let changed = overrides.keys().any(|k| k != "reaction_cfl");
        values.extend(overrides.clone());
        values.insert("mixture".into(), if changed { "custom" } else { name }.into());
        let chemistry: Self = serde_json::from_value(Value::Object(values))?;
        chemistry.validate()?;
        Ok(chemistry)
    }

    /// The fixed chemistry of files written before v3.0.
    pub fn legacy() -> Self {
        Self {
            mixture: "legacy".into(),
            heat_release: 1.41584e8,
            gamma_reactant: 1.4,
            gamma_product: 4.5 / 3.5,
            molar_mass_reactant: (2.0 * 2.016 + 32.0) / 3.0,
            molar_mass_product: 18.016,
            pre_exponential: 1.76e5,
            activation_energy: 17.15 * 4184.0 * GAS_CONSTANT / 8.314,
            pressure_exponent: 0.0,
            reference_pressure: 101325.0,
            exothermic_factor: 5.0,
            reaction_cfl: 0.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let positive = [
            self.gamma_reactant - 1.0,
            self.gamma_product - 1.0,
            self.molar_mass_reactant,
            self.molar_mass_product,
            self.pre_exponential,
            self.reference_pressure,
            self.exothermic_factor,
        ];
        let nonnegative = [self.heat_release, self.activation_energy, self.reaction_cfl];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || nonnegative.iter().any(|v| !v.is_finite() || *v < 0.0)
            || !self.pressure_exponent.is_finite()
        {
            return invalid("Invalid chemistry parameters");
        }
        Ok(())
    }

    /// Moles per kilogram [kmol/kg] at a reactant mass fraction.
    #[inline(always)]
    fn moles(&self, fraction: f64) -> f64 {
        fraction / self.molar_mass_reactant + (1.0 - fraction) / self.molar_mass_product
    }

    /// Constant-volume heat capacity over the universal constant.
    #[inline(always)]
    fn capacity(&self, fraction: f64) -> f64 {
        fraction / (self.molar_mass_reactant * (self.gamma_reactant - 1.0))
            + (1.0 - fraction) / (self.molar_mass_product * (self.gamma_product - 1.0))
    }

    /// Heat-capacity ratio of the ideal blend of both gases.
    #[inline(always)]
    pub fn gamma(&self, fraction: f64) -> f64 {
        1.0 + self.moles(fraction) / self.capacity(fraction)
    }

    /// Specific gas constant [J/(kg K)].
    pub fn gas_constant(&self, fraction: f64) -> f64 {
        1000.0 * GAS_CONSTANT * self.moles(fraction)
    }

    /// Temperature [K] of an internal energy density.
    pub fn temperature(&self, rho: f64, internal: f64, fraction: f64) -> f64 {
        internal / (rho * (1000.0 * GAS_CONSTANT * self.capacity(fraction)))
    }

    /// Rate [1/s] of the one-step and induction reactions.
    pub fn rate(&self, temperature: f64, pressure: f64) -> f64 {
        let rate = self.pre_exponential * (-self.activation_energy / (GAS_CONSTANT * temperature)).exp();
        if self.pressure_exponent == 0.0 {
            rate
        } else {
            rate * (pressure / self.reference_pressure).powf(self.pressure_exponent)
        }
    }
}

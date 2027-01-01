"""Parameters of reduced thermodynamics and kinetics for gas mixtures.

A chemistry is a dict with the parameters of one premixed gas that
burns from a reactant to a product. ``mixtures.json`` in this package
holds the catalog, an identical copy of ``spec/mixtures.json``. Every
parameter can be overridden, so other gases need no code changes.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).with_name("mixtures.json")
DEFAULT_MIXTURE = "h2_o2"
GAS_CONSTANT = 8.314462618  # J/(mol K)

# The fixed chemistry of files written before v3.0.
LEGACY = dict(
    mixture="legacy",
    heat_release=1.41584e8,
    gamma_reactant=1.4,
    gamma_product=4.5 / 3.5,
    molar_mass_reactant=(2 * 2.016 + 32.0) / 3,
    molar_mass_product=18.016,
    pre_exponential=1.76e5,
    activation_energy=17.15 * 4184.0 * GAS_CONSTANT / 8.314,
    pressure_exponent=0.0,
    reference_pressure=101325.0,
    exothermic_factor=5.0,
    reaction_cfl=0.0,
)
PARAMETERS = tuple(k for k in LEGACY if k != "mixture")
POSITIVE = set(PARAMETERS) - {
    "heat_release",
    "activation_energy",
    "pressure_exponent",
    "reaction_cfl",
}


@lru_cache(maxsize=1)
def _catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    if data.get("format") != "TORCH mixtures" or data.get("version") != 1:
        raise ValueError("Unsupported mixture catalog")
    return data


def mixture_names():
    """Identifiers of the catalog mixtures."""
    return tuple(m["id"] for m in _catalog()["mixtures"])


def get_mixture(name):
    """One catalog entry with its reference detonation."""
    for mixture in _catalog()["mixtures"]:
        if mixture["id"] == name:
            return mixture
    raise ValueError(
        f"Unknown mixture {name!r}; choose one of {mixture_names()}"
    )


def make_chemistry(mixture=None, overrides=None):
    """Complete chemistry from a catalog mixture and changed values."""
    name = DEFAULT_MIXTURE if mixture is None else mixture
    result = dict(
        mixture=name, **get_mixture(name)["chemistry"], reaction_cfl=0.0
    )
    changes = dict(overrides or {})
    if set(changes) - {"reaction_cfl"}:
        result["mixture"] = "custom"
    result.update(changes)
    return validate_chemistry(result)


def validate_chemistry(chemistry):
    """Check names and ranges; return plain floats."""
    wrong = set(chemistry) ^ {"mixture", *PARAMETERS}
    if wrong:
        raise ValueError(
            f"Unknown or missing chemistry parameters {sorted(wrong)}"
        )
    result = dict(mixture=str(chemistry["mixture"]))
    for key in PARAMETERS:
        value = chemistry[key]
        if isinstance(value, (bool, str)) or not np.isscalar(value):
            raise ValueError(f"{key} must be a number")
        value = float(value)
        if (
            not np.isfinite(value)
            or (key in POSITIVE and value <= 0)
            or (key != "pressure_exponent" and value < 0)
            or (key.startswith("gamma") and value <= 1)
        ):
            raise ValueError(f"Invalid {key}")
        result[key] = value
    return result


def specific_moles(fraction, chemistry):
    """Moles per kilogram [kmol/kg] of reactant mass fraction."""
    return (
        fraction / chemistry["molar_mass_reactant"]
        + (1 - fraction) / chemistry["molar_mass_product"]
    )


def heat_capacity(fraction, chemistry):
    """Constant-volume heat capacity over the universal constant."""
    c = chemistry
    return fraction / (
        c["molar_mass_reactant"] * (c["gamma_reactant"] - 1)
    ) + (1 - fraction) / (c["molar_mass_product"] * (c["gamma_product"] - 1))


def mixture_gamma(fraction, chemistry):
    """Heat-capacity ratio of the ideal blend of both gases."""
    return 1 + specific_moles(fraction, chemistry) / heat_capacity(
        fraction, chemistry
    )


def gas_constant(fraction, chemistry):
    """Specific gas constant [J/(kg K)]."""
    return 1000 * GAS_CONSTANT * specific_moles(fraction, chemistry)


def reaction_rate(temperature, pressure, chemistry):
    """Rate [1/s] of the one-step and induction reactions."""
    c = chemistry
    rate = c["pre_exponential"] * np.exp(
        -c["activation_energy"] / (GAS_CONSTANT * temperature)
    )
    if c["pressure_exponent"] != 0:
        rate = rate * (pressure / c["reference_pressure"]) ** c[
            "pressure_exponent"
        ]
    return rate

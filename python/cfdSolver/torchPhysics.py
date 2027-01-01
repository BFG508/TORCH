"""State conversions, temperature and the reaction step.

All functions accept states with any number of spatial axes. Component
order is ``[rho, rho*u_1, ..., rho*u_d, E]`` for conservative states and
``[rho, u_1, ..., u_d, p]`` for primitive states, in SI units.
"""

import numpy as np

from .torchChemistry import (
    GAS_CONSTANT,
    heat_capacity,
    mixture_gamma,
    reaction_rate,
)

LIMITERS = ("VanLeer", "Albada", "MINBEE", "Superbee", "Unos")
FLUXES = ("hllc", "rusanov")
KINETIC_MODELS = ("arrhenius", "znd")

POSITIVITY_FLOOR = 1e-12


def kinetic_energy(state):
    """Kinetic energy density from a conservative state."""
    return 0.5 * np.sum(state[1:-1] ** 2, axis=0) / state[0]


def primitive(state, gamma):
    """Convert conservative components to primitive components."""
    p = np.array(state, dtype=float, copy=True)
    p[1:-1] /= state[0]
    p[-1] = (gamma - 1) * (state[-1] - kinetic_energy(state))
    return p


def conservative(p, gamma):
    """Convert primitive components to conservative components."""
    u = np.array(p, dtype=float, copy=True)
    u[1:-1] *= p[0]
    u[-1] = p[-1] / (gamma - 1) + 0.5 * p[0] * np.sum(p[1:-1] ** 2, axis=0)
    return u


def physical_state(state):
    """True when every density and internal energy is finite and
    positive.
    """
    state = np.asarray(state)
    return bool(
        np.isfinite(state).all()
        and np.all(state[0] > POSITIVITY_FLOOR)
        and np.all(state[-1] - kinetic_energy(state) > POSITIVITY_FLOOR)
    )


def temperature(state, fraction, chemistry):
    """Ideal-gas temperature [K] of a reacting mixture."""
    internal = np.maximum(state[-1] - kinetic_energy(state), POSITIVITY_FLOOR)
    return _kelvin(internal, state[0], fraction, chemistry)


def _kelvin(internal, rho, fraction, chemistry):
    capacity = 1000 * GAS_CONSTANT * heat_capacity(fraction, chemistry)
    return internal / (np.maximum(rho, POSITIVITY_FLOOR) * capacity)


def _rate(internal, rho, fraction, chemistry):
    internal = np.maximum(internal, POSITIVITY_FLOOR)
    pressure = (mixture_gamma(fraction, chemistry) - 1) * internal
    return reaction_rate(
        _kelvin(internal, rho, fraction, chemistry), pressure, chemistry
    )


def reaction_step(state, fraction, induction, chemistry):
    """Largest step that keeps the fastest fraction change below
    ``reaction_cfl``; infinite when that limit is off.
    """
    if chemistry["reaction_cfl"] == 0:
        return np.inf
    internal = state[-1] - kinetic_energy(state)
    rate = _rate(internal, state[0], fraction, chemistry)
    change = rate * fraction
    if induction is not None:
        change = np.where(
            induction > 0, rate, change * chemistry["exothermic_factor"]
        )
    fastest = float(np.max(change))
    return chemistry["reaction_cfl"] / fastest if fastest > 0 else np.inf


def _validate_fraction(values, shape, name):
    values = np.asarray(values, dtype=float)
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError(
            f"{name} must have one value in [0,1] per cell"
        )
    return values


def react(
    state, fraction, induction, dt, chemistry, model="arrhenius"
):
    """Advance chemistry over ``dt`` with an exponential midpoint rule.

    Arrhenius depletes the reactant at the mixture's reaction rate. The
    ZND model first consumes the induction variable at that rate and
    then releases heat at ``exothermic_factor`` times it. Returns the
    new conservative state, reactant fraction and induction variable
    (``None`` for Arrhenius).
    """
    if model not in KINETIC_MODELS:
        raise ValueError(f"Unknown kinetic model: {model}")
    if not np.isfinite(dt) or dt < 0:
        raise ValueError("Reaction time must be finite and nonnegative")
    state = np.asarray(state, dtype=float)
    shape = state.shape[1:]
    if not physical_state(state):
        raise ValueError("Reaction requires a physical conservative state")
    fraction = _validate_fraction(fraction, shape, "Reactant fraction")
    if model == "znd":
        induction = _validate_fraction(
            np.ones(shape) if induction is None else induction,
            shape,
            "Induction fraction",
        )
    rho = state[0]
    internal = state[-1] - kinetic_energy(state)

    def advance(rate, duration):
        if model == "znd":
            active = np.maximum(
                0.0, duration - induction / np.maximum(rate, 1e-300)
            )
            burning = chemistry["exothermic_factor"] * rate * active
            lam = fraction * np.exp(-burning)
            beta = np.clip(induction - rate * duration, 0.0, 1.0)
        else:
            lam = fraction * np.exp(-rate * duration)
            beta = None
        released = chemistry["heat_release"] * rho * (fraction - lam)
        return lam, internal + released, beta

    lam_mid, energy_mid, _ = advance(
        _rate(internal, rho, fraction, chemistry), 0.5 * dt
    )
    lam, energy, beta = advance(
        _rate(energy_mid, rho, lam_mid, chemistry), dt
    )
    result = state.copy()
    result[-1] += energy - internal
    return result, lam, beta

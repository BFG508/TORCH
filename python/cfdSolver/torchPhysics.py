"""Thermodynamics, state conversions and reduced H2/O2 kinetics.

All functions accept states with any number of spatial axes. Component
order is ``[rho, rho*u_1, ..., rho*u_d, E]`` for conservative states and
``[rho, u_1, ..., u_d, p]`` for primitive states, in SI units.
"""

import numpy as np

LIMITERS = ("VanLeer", "Albada", "MINBEE", "Superbee", "Unos")
FLUXES = ("hllc", "rusanov")
KINETIC_MODELS = ("arrhenius", "znd")

UNIVERSAL_GAS_CONSTANT = 8314.46  # J/(kmol K), molar masses in kg/kmol
ARRHENIUS_GAS_CONSTANT = 8.314  # J/(mol K), used with the activation
HEAT_RELEASE = 1.41584e8  # J/kg of reactant
ACTIVATION_ENERGY = 17.15 * 4184.0  # J/mol
PRE_EXPONENTIAL = 1.76e5  # 1/s
ZND_EXOTHERMIC_FACTOR = 5.0
MOLAR_MASSES = (2.016, 32.0, 18.016)  # H2, O2, H2O in kg/kmol
POSITIVITY_FLOOR = 1e-12


def mixture_gamma(fraction):
    """Composition-dependent heat-capacity ratio (4.5-lam)/(3.5-lam)."""
    return (4.5 - fraction) / (3.5 - fraction)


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


def molar_mass(fraction):
    """Mixture molar mass [kg/kmol] of 2H2+O2 reactant and H2O."""
    h2, o2, h2o = MOLAR_MASSES
    return fraction * (2 / 3) * h2 + fraction * (1 / 3) * o2 + (
        1 - fraction
    ) * h2o


def temperature(state, fraction):
    """Ideal-gas temperature [K] of a reacting mixture."""
    gamma = mixture_gamma(fraction)
    rho = np.maximum(state[0], POSITIVITY_FLOOR)
    pressure = np.maximum(
        (gamma - 1) * (state[-1] - kinetic_energy(state)), POSITIVITY_FLOOR
    )
    return pressure * molar_mass(fraction) / (rho * UNIVERSAL_GAS_CONSTANT)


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


def react(state, fraction, induction, dt, model="arrhenius"):
    """Advance chemistry over ``dt`` with an exponential midpoint rule.

    Arrhenius depletes the reactant at ``A exp(-Ea/(R T))``. The reduced
    ZND model first consumes the induction variable at the same rate and
    releases heat at ``5 A exp(-Ea/(R T))`` once induction is complete.
    Returns the new conservative state, reactant fraction and induction
    variable (``None`` for Arrhenius).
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

    def rate_at(lam, energy):
        gamma = mixture_gamma(lam)
        pressure = np.maximum((gamma - 1) * energy, POSITIVITY_FLOOR)
        kelvin = np.maximum(
            pressure
            * molar_mass(lam)
            / (np.maximum(rho, POSITIVITY_FLOOR) * UNIVERSAL_GAS_CONSTANT),
            POSITIVITY_FLOOR,
        )
        return PRE_EXPONENTIAL * np.exp(
            -ACTIVATION_ENERGY / (ARRHENIUS_GAS_CONSTANT * kelvin)
        )

    def advance(rate, duration):
        if model == "znd":
            active = np.maximum(
                0.0, duration - induction / np.maximum(rate, 1e-300)
            )
            lam = fraction * np.exp(-ZND_EXOTHERMIC_FACTOR * rate * active)
            beta = np.clip(induction - rate * duration, 0.0, 1.0)
        else:
            lam = fraction * np.exp(-rate * duration)
            beta = None
        return lam, internal + HEAT_RELEASE * rho * (fraction - lam), beta

    lam_mid, energy_mid, _ = advance(rate_at(fraction, internal), 0.5 * dt)
    lam, energy, beta = advance(rate_at(lam_mid, energy_mid), dt)
    result = state.copy()
    result[-1] += energy - internal
    return result, lam, beta

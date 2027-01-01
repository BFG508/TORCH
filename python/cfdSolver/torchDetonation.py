"""Ideal detonations of a mixture: Chapman-Jouguet and ZND solutions."""

import numpy as np

from .torchChemistry import gas_constant, mixture_gamma, reaction_rate

HALVING_POINTS = 400
HALVINGS = 10


def chapman_jouguet(chemistry, pressure, temperature):
    """Steady sonic detonation into gas at rest.

    Returns the speed, the burned (CJ) state and the shocked (von
    Neumann) state, or ``None`` when the gas supports no detonation.
    """
    c = chemistry
    g1, g2 = mixture_gamma(1.0, c), mixture_gamma(0.0, c)
    a = gas_constant(1.0, c) * temperature
    rho = pressure / a
    enthalpy = g1 / (g1 - 1) * a + c["heat_release"]
    b = (g2 * g2 - 1) * enthalpy - g2 * g2 * a
    discriminant = b * b - (g2 * a) ** 2
    if b <= 0 or discriminant <= 0:
        return None
    square = b + np.sqrt(discriminant)
    if square <= g1 * a:
        return None
    speed = np.sqrt(square)
    total = pressure + rho * square
    burned = total / (1 + g2)
    velocity = g2 * burned / (rho * speed)
    mach = square / (g1 * a)
    shocked = pressure * (1 + 2 * g1 / (g1 + 1) * (mach - 1))
    ratio = (g1 + 1) * mach / ((g1 - 1) * mach + 2)
    return dict(
        speed=float(speed),
        initial_pressure=float(pressure),
        initial_temperature=float(temperature),
        initial_density=float(rho),
        pressure=float(burned),
        density=float(rho * speed / velocity),
        temperature=float(
            burned * velocity / (rho * speed) / gas_constant(0.0, c)
        ),
        shocked_pressure=float(shocked),
        shocked_density=float(rho * ratio),
        shocked_temperature=float(
            shocked / (rho * ratio) / gas_constant(1.0, c)
        ),
    )


def znd_profile(chemistry, pressure, temperature, model="arrhenius"):
    """Steady reaction zone behind the Chapman-Jouguet shock.

    Returns ``None`` or the CJ dict with ``half_reaction_length`` and
    the arrays ``distance`` from the shock, ``reactant``, ``induction``
    and laboratory-frame ``primitive`` ``[rho, u, p]``.
    """
    c = chemistry
    result = chapman_jouguet(c, pressure, temperature)
    if result is None:
        return None
    speed, rho = result["speed"], result["initial_density"]
    flux = rho * speed
    total = pressure + flux * speed
    g1 = mixture_gamma(1.0, c)
    energy = (
        g1 / (g1 - 1) * pressure / rho + c["heat_release"] + 0.5 * speed**2
    )
    step = np.log(2.0) / HALVING_POINTS
    lam = np.exp(-step * np.arange(HALVINGS * HALVING_POINTS + 1))
    g = mixture_gamma(lam, c)
    ratio = g / (g - 1)
    b = ratio * total / flux
    root = b * b - 4 * (ratio - 0.5) * (energy - lam * c["heat_release"])
    if np.any(root < -1e-9 * b * b):
        return None
    velocity = (b - np.sqrt(np.maximum(root, 0.0))) / (2 * (ratio - 0.5))
    p = total - flux * velocity
    density = flux / velocity
    kelvin = p / (density * gas_constant(lam, c))
    rate = reaction_rate(kelvin, p, c)
    start = 0.0
    induction = np.zeros_like(lam)
    if model == "znd":
        start = velocity[0] / rate[0]
        rate = rate * c["exothermic_factor"]
    weight = velocity / rate
    distance = start + step * np.concatenate(
        ([0.0], np.cumsum(0.5 * (weight[1:] + weight[:-1])))
    )
    primitive = np.array([density, speed - velocity, p])
    half = float(distance[HALVING_POINTS])
    if model == "znd":
        distance = np.concatenate(([0.0], distance))
        lam = np.concatenate(([1.0], lam))
        induction = np.concatenate(([1.0], induction))
        primitive = np.concatenate((primitive[:, :1], primitive), axis=1)
    return dict(
        result,
        half_reaction_length=half,
        distance=distance,
        reactant=lam,
        induction=induction,
        primitive=primitive,
    )


def detonation_report(session):
    """Ideal detonation of the coldest unburned gas in a session and the
    number of cells that resolve it; ``None`` if there is none.
    """
    c = session.config
    if not c["reactive"]:
        return None
    lam = np.ravel(session.lam)
    p = np.ravel(session.primitive[-1])
    rho = np.ravel(session.state[0])
    kelvin = p / (rho * gas_constant(lam, c["chemistry"]))
    kelvin = np.where(lam >= 0.5, kelvin, np.inf)
    cell = int(np.argmin(kelvin))
    if not np.isfinite(kelvin[cell]):
        return None
    result = znd_profile(
        c["chemistry"], p[cell], kelvin[cell], c["kinetic_model"]
    )
    if result is None:
        return None
    for key in ("distance", "reactant", "induction", "primitive"):
        del result[key]
    angular = {
        "cartesian": (),
        "cylindrical": (1,) if c["dimension"] == 3 else (),
        "annular": (1,),
        "spherical": (1, 2),
    }[c["geometry"]]
    width = max(
        length / n
        for k, (length, n) in enumerate(
            zip(c["lengths_xyz"], c["counts_xyz"])
        )
        if k not in angular
    )
    if "amr" in c:
        width /= 2 ** c["amr"]["max_level"]
    result["cells_per_half_reaction"] = float(
        result["half_reaction_length"] / width
    )
    return result

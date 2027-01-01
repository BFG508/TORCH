"""Derive the parameters of a TORCH mixture with Cantera.

    python fixtures/calibrate.py "H2:2, O2:1" --mechanism h2o2.yaml

Prints a ``chemistry`` object for a case file. The equilibrium
Chapman-Jouguet state fixes the product properties and the effective
heat release, so the reduced model recovers the detonation speed and
pressure of full equilibrium chemistry. The induction rate is
fitted to constant-volume ignition delays behind shocks within 15% of
that speed and at 0.5 to 2 times the initial pressure. The fit uses the
temperature and pressure that the reduced model has behind the same
shock. Only this script needs Cantera and SciPy.
"""

import argparse
import json

import cantera as ct
import numpy as np
from scipy.optimize import brentq, minimize_scalar

R = ct.gas_constant


def chapman_jouguet(gas, pressure, temperature, composition):
    """Speed and state of the minimum-speed equilibrium detonation."""
    gas.TPX = temperature, pressure, composition
    v1, h1 = gas.v, gas.h

    def burned(v2):
        def energy(t2):
            gas.TDX = t2, 1 / v2, composition
            gas.equilibrate("TV", rtol=1e-10)
            return gas.h - h1 - 0.5 * (gas.P - pressure) * (v1 + v2)

        gas.TD = brentq(energy, 1500, 6000, xtol=1e-8), 1 / v2
        return gas.P

    def speed(ratio):
        v2 = v1 / ratio
        return v1 * np.sqrt((burned(v2) - pressure) / (v1 - v2))

    best = minimize_scalar(
        speed, bounds=(1.5, 2.1), method="bounded", options={"xatol": 1e-7}
    )
    d, v2 = best.fun, v1 / best.x
    p2 = burned(v2)
    gamma = (d / best.x) ** 2 / (p2 * v2)
    return dict(
        speed=d,
        pressure=p2,
        temperature=gas.T,
        gamma=gamma,
        molar_mass=gas.mean_molecular_weight,
    )


def shocked(gas, pressure, temperature, composition, speed):
    """Frozen state behind a shock of the given speed."""
    gas.TPX = temperature, pressure, composition
    v1, h1 = gas.v, gas.h

    def mass(t2, v2):
        p2 = pressure + speed**2 / v1 * (1 - v2 / v1)
        return R * t2 / (gas.mean_molecular_weight * v2) - p2

    def energy(v2):
        p2 = pressure + speed**2 / v1 * (1 - v2 / v1)
        t2 = p2 * v2 * gas.mean_molecular_weight / R
        gas.TP = t2, p2
        return gas.h - h1 - 0.5 * speed**2 * (1 - (v2 / v1) ** 2)

    v2 = brentq(energy, 0.04 * v1, 0.6 * v1)
    energy(v2)
    return gas.T, gas.P


def ignition(gas, temperature, pressure, composition):
    """Induction time and width of the heat-release pulse [s]."""
    gas.TPX = temperature, pressure, composition
    reactor = ct.IdealGasReactor(gas, clone=False)
    net = ct.ReactorNet([reactor])
    times, temperatures = [0.0], [temperature]
    while net.time < 1 and len(times) < 20000:
        net.step()
        times.append(net.time)
        temperatures.append(reactor.T)
        if reactor.T > temperature + 500 and len(times) > 50:
            slope = np.diff(temperatures[-20:]) / np.diff(times[-20:])
            if slope[-1] < 1e-3 * np.max(np.gradient(temperatures, times)):
                break
    slope = np.gradient(temperatures, times)
    peak = int(np.argmax(slope))
    return times[peak], (max(temperatures) - temperature) / slope[peak]


def calibrate(composition, mechanism, pressure, temperature):
    gas = ct.Solution(mechanism)
    gas.TPX = temperature, pressure, composition
    gamma, mass = gas.cp / gas.cv, gas.mean_molecular_weight
    cj = chapman_jouguet(gas, pressure, temperature, composition)
    t_vn, p_vn = shocked(
        gas, pressure, temperature, composition, cj["speed"]
    )
    # Heat release that gives this speed in the two-gamma model.
    a = R * temperature / mass
    g, x = cj["gamma"], cj["speed"] ** 2
    total = ((x**2 + (g * a) ** 2) / (2 * x) + g * g * a) / (g * g - 1)
    heat = total - gamma / (gamma - 1) * a
    # log(tau) = -log(A) - n*log(p/p0) + (Ea/R)/T
    rows, rhs = [], []
    for factor in np.linspace(0.85, 1.15, 7):
        mach = (factor * cj["speed"]) ** 2 / (gamma * a)
        jump = 1 + 2 * gamma / (gamma + 1) * (mach - 1)
        ratio = (gamma + 1) * mach / ((gamma - 1) * mach + 2)
        t_model = temperature * jump / ratio
        for p in np.array([0.5, 1.0, 2.0]) * pressure:
            state = shocked(
                gas, p, temperature, composition, factor * cj["speed"]
            )
            rows.append([1.0, np.log(p * jump / ct.one_atm), 1 / t_model])
            rhs.append(np.log(ignition(gas, *state, composition)[0]))
    # The large weight makes the fit exact for the ideal detonation.
    weight = np.ones(len(rows))
    weight[len(rows) // 2] = 1e4
    fit, *_ = np.linalg.lstsq(
        np.array(rows) * weight[:, None], rhs * weight, rcond=None
    )
    error = np.max(np.abs(np.array(rows) @ fit - rhs))
    induction, pulse = ignition(gas, t_vn, p_vn, composition)
    chemistry = dict(
        heat_release=heat,
        gamma_reactant=gamma,
        gamma_product=g,
        molar_mass_reactant=mass,
        molar_mass_product=cj["molar_mass"],
        pre_exponential=np.exp(-fit[0]),
        activation_energy=fit[2] * R / 1000,
        pressure_exponent=-fit[1],
        reference_pressure=ct.one_atm,
        exothermic_factor=induction / pulse,
    )
    reference = dict(
        cj,
        initial_pressure=pressure,
        initial_temperature=temperature,
        shocked_temperature=t_vn,
        shocked_pressure=p_vn,
        induction_time=induction,
        largest_fit_factor=np.exp(error),
    )
    return chemistry, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("composition", help='mole fractions, "H2:2, O2:1"')
    parser.add_argument("--mechanism", default="gri30.yaml")
    parser.add_argument("--pressure", type=float, default=ct.one_atm)
    parser.add_argument("--temperature", type=float, default=298.15)
    a = parser.parse_args()
    parts = calibrate(a.composition, a.mechanism, a.pressure, a.temperature)
    names = "chemistry", "reference"
    result = {
        name: {k: float(f"{v:.5g}") for k, v in part.items()}
        for name, part in zip(names, parts)
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Mixtures, ideal detonations, one-way inlets and probes."""

import unittest

import numpy as np

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

from cfdSolver import (
    Simulation,
    chapman_jouguet,
    get_mixture,
    make_chemistry,
    mixture_names,
    znd_profile,
)
from cfdSolver.torchBoundaries import ghost
from cfdSolver.torchCase import run_case
from cfdSolver.torchVerification import verify_case


def standard(name):
    return (1.0, 1.0) if name == "ideal" else (101325.0, 298.15)


class MixtureTests(unittest.TestCase):
    def test_every_mixture_reproduces_its_reference_detonation(self):
        for name in mixture_names():
            reference = get_mixture(name)["reference"]
            result = chapman_jouguet(make_chemistry(name), *standard(name))
            for key in ("speed", "pressure", "temperature"):
                with self.subTest(mixture=name, key=key):
                    self.assertLess(
                        abs(result[key] / reference[key] - 1), 1e-3
                    )

    def test_detonation_satisfies_the_jump_conditions(self):
        for name in mixture_names():
            c = make_chemistry(name)
            wave = znd_profile(c, *standard(name))
            rho, u, p = wave["primitive"]
            d, r1 = wave["speed"], wave["initial_density"]
            np.testing.assert_allclose(rho * (d - u), r1 * d, rtol=1e-12)
            np.testing.assert_allclose(
                p + rho * (d - u) ** 2,
                wave["initial_pressure"] + r1 * d * d,
                rtol=1e-12,
            )
            self.assertAlmostEqual(p[0] / wave["shocked_pressure"], 1)
            sound = np.sqrt(
                c["gamma_product"] * wave["pressure"] / wave["density"]
            )
            burned = d * r1 / wave["density"]
            self.assertAlmostEqual(burned / sound, 1)
        ideal = znd_profile(make_chemistry("ideal"), 1.0, 1.0)
        self.assertAlmostEqual(ideal["speed"], 6.80947, places=5)
        self.assertAlmostEqual(ideal["half_reaction_length"], 1, places=6)

    def test_closed_vessel_releases_the_mixture_energy(self):
        for model in ("arrhenius", "znd"):
            p = np.array([np.ones(4), np.zeros(4), np.full(4, 2e6)])
            s = Simulation(
                p,
                [1.0],
                t_end=1e-3,
                boundaries=["wall"],
                reactive=True,
                mixture="h2_air",
                kinetic_model=model,
            )
            before = s.integral[-1]
            s.run()
            self.assertLess(s.lam.max(), 1e-6)
            released = (s.integral[-1] - before) / s.integral[0]
            heat = s.config["chemistry"]["heat_release"]
            self.assertAlmostEqual(released / heat, 1, places=5)
            self.assertLess(abs(s.balance_residual[-1]) / before, 1e-12)

    def test_simulated_detonation_has_the_ideal_speed(self):
        check, rows = verify_case("detonation", 1, "hllc", (100, 200), 0.3)
        self.assertTrue(check["passed"], rows)

    def test_overrides_and_invalid_parameters(self):
        c = make_chemistry("h2_air", dict(heat_release=1e6))
        self.assertEqual((c["mixture"], c["heat_release"]), ("custom", 1e6))
        self.assertEqual(
            make_chemistry("h2_air", dict(reaction_cfl=0.1))["mixture"],
            "h2_air",
        )
        for bad in (
            dict(gamma_product=1.0),
            dict(heat_release=-1.0),
            dict(molar_mass_reactant=0.0),
            dict(pre_exponential=float("nan")),
            dict(activation_energy="high"),
            dict(unknown=1.0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make_chemistry("h2_o2", bad)
        with self.assertRaises(ValueError):
            make_chemistry("kerosene")
        with self.assertRaises(ValueError):
            Simulation.preset("sod_standard", mixture="h2_o2")
        inert = make_chemistry("h2_o2", dict(heat_release=0.0))
        self.assertIsNone(chapman_jouguet(inert, 101325.0, 298.15))

    def test_reaction_step_limit(self):
        steps = []
        for limit in (0.0, 0.01):
            s = Simulation.preset(
                "detonation_tube_1d", [60], chemistry=dict(reaction_cfl=limit)
            )
            s.step()
            steps.append(s.time)
        self.assertLess(steps[1], steps[0])


class InletAndProbeTests(unittest.TestCase):
    def test_one_way_reservoir(self):
        face = dict(
            type="stagnation_inlet",
            total_pressure=2.0,
            total_temperature=1.0,
            gas_constant=1.0,
            one_way=True,
        )
        # Closed, subsonic and choked cells.
        p = np.array([[1.0] * 3, [0.3] * 3, [3.0, 1.8, 0.1]])
        q, _, _ = ghost(p, 1.4, [], face, 0, -1, None)
        np.testing.assert_array_equal(q[:, 0], [1.0, -0.3, 3.0])
        sound = np.sqrt(1.4 * q[2] / q[0])
        mach = q[1] / sound
        self.assertTrue(0 < mach[1] < 1)
        self.assertAlmostEqual(mach[2], 1)
        total = q[2] * (1 + 0.2 * mach**2) ** 3.5
        np.testing.assert_allclose(total[1:], 2.0)

    def test_probes_time_a_shock(self):
        case = dict(
            preset="sod_standard",
            cells=[200],
            outputs=dict(probes=[[0.7], [0.75], [0.8]]),
        )
        for adaptive in (False, dict(max_level=1)):
            session, report = run_case(dict(case, adaptive=adaptive))
            speeds = report["probes"]["wave_speed"]
            # Exact shock speed of the Sod problem.
            np.testing.assert_allclose(speeds, 1.7522, rtol=0.02)
        with self.assertRaises(ValueError):
            run_case(dict(case, outputs=dict(probes=[[2.0]])))


if __name__ == "__main__":
    unittest.main()

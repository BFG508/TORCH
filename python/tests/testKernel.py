"""Physics, fluxes and the finite-volume kernel."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

from cfdSolver import (
    FLUXES,
    LIMITERS,
    Simulation,
    conservative,
    exact_riemann,
    exit_thrust,
    get_preset,
    make_chemistry,
    mixture_gamma,
    physical_state,
    preset_names,
    primitive,
    react,
    riemann_errors,
    temperature,
)
from cfdSolver.torchFlux import flux_function, hllc_flux, rusanov_flux


def random_faces(dim, seed=7):
    rng = np.random.default_rng(seed)
    left = 1 + rng.random((dim + 2, 40))
    right = 1 + rng.random((dim + 2, 40))
    left[1:-1] -= 1.5
    right[1:-1] -= 1.5
    return left, right, 1.2 + 0.2 * rng.random(40), 1.2 + 0.2 * rng.random(40)


GAS = make_chemistry("h2_o2")


class PhysicsTests(unittest.TestCase):
    def test_conversion_round_trip_and_mixture_gamma(self):
        for dim in (1, 2, 3):
            p, _, g, _ = random_faces(dim)
            np.testing.assert_allclose(
                primitive(conservative(p, g), g), p, rtol=1e-12
            )
        self.assertAlmostEqual(mixture_gamma(1.0, GAS), 1.4016)
        self.assertAlmostEqual(mixture_gamma(0.0, GAS), 1.1286)
        self.assertFalse(physical_state(np.array([[1.0], [2.0], [1.0]])))

    def test_si_temperature(self):
        p = np.array([[1.0], [0.0], [101325.0]])
        kelvin = temperature(conservative(p, 1.4016), np.ones(1), GAS)[0]
        self.assertAlmostEqual(kelvin, 101325 * 12.01 / 8314.462618, places=8)

    def test_chemistry_is_dimension_independent_and_conserves_energy(self):
        for model in ("arrhenius", "znd"):
            values = []
            for dim in (1, 2, 3):
                p = np.ones((dim + 2, *([3] * dim)))
                p[1:-1] = 100.0 / np.sqrt(dim)
                p[-1] = 2e6
                lam = np.full(p.shape[1:], 0.8)
                state = conservative(p, mixture_gamma(lam, GAS))
                new, l1, b1 = react(state, lam, None, 2e-9, GAS, model)
                np.testing.assert_array_equal(new[:-1], state[:-1])
                np.testing.assert_allclose(
                    new[-1] - state[-1],
                    GAS["heat_release"] * state[0] * (lam - l1),
                    rtol=1e-8,
                    atol=1e-6,
                )
                self.assertEqual(b1 is None, model == "arrhenius")
                values.append(l1.ravel()[0])
            np.testing.assert_allclose(values, values[0], rtol=1e-12)

    def test_chemistry_is_second_order_in_time(self):
        p = np.array([[1.0], [0.0], [1.2e6]])
        lam = np.ones(1)
        state = conservative(p, mixture_gamma(lam, GAS))

        def integrate(n):
            u, q = state, lam
            for _ in range(n):
                u, q, _ = react(u, q, None, 3e-9 / n, GAS)
            return q[0]

        exact = integrate(2048)
        errors = [abs(integrate(n) - exact) for n in (8, 16, 32)]
        self.assertGreater(np.log2(errors[0] / errors[1]), 1.7)
        self.assertGreater(np.log2(errors[1] / errors[2]), 1.7)

    def test_znd_induction_delays_heat_release(self):
        p = np.array([[1.0], [0.0], [1e6]])
        state = conservative(p, 1.4)
        new, lam, beta = react(
            state, np.ones(1), np.ones(1), 1e-9, GAS, "znd"
        )
        self.assertEqual(lam[0], 1.0)
        self.assertLess(beta[0], 1.0)
        np.testing.assert_array_equal(new, state)

    def test_invalid_chemistry_inputs(self):
        state = conservative(np.array([[1.0], [0.0], [1e5]]), 1.4)
        for args in (
            (state, np.array([1.1]), None, 1e-6, GAS),
            (state, np.ones(2), None, 1e-6, GAS),
            (state, np.ones(1), np.array([-0.1]), 1e-6, GAS, "znd"),
            (state, np.ones(1), None, -1.0, GAS),
            (state, np.ones(1), None, 1e-6, GAS, "other"),
            (-state, np.ones(1), None, 1e-6, GAS),
        ):
            with self.assertRaises(ValueError):
                react(*args)


class FluxTests(unittest.TestCase):
    def test_consistency_with_the_physical_flux(self):
        for dim in (1, 2, 3):
            p, _, g, _ = random_faces(dim)
            for direction in range(dim):
                expected = conservative(p, g) * p[direction + 1]
                expected[direction + 1] += p[-1]
                expected[-1] += p[direction + 1] * p[-1]
                for flux in (hllc_flux, rusanov_flux):
                    np.testing.assert_allclose(
                        flux(p, p, g, g, direction), expected, atol=1e-12
                    )

    def test_mirror_symmetry_and_axis_permutation(self):
        left, right, gl, gr = random_faces(3)
        for flux in (hllc_flux, rusanov_flux):
            forward = flux(left, right, gl, gr, 0)
            ml, mr = right.copy(), left.copy()
            ml[1] *= -1
            mr[1] *= -1
            mirrored = flux(ml, mr, gr, gl, 0)
            mirrored[[0, 2, 3, 4]] *= -1
            np.testing.assert_allclose(mirrored, forward, atol=1e-12)
            order = [0, 2, 1, 3, 4]
            np.testing.assert_allclose(
                flux(left[order], right[order], gl, gr, 1)[order],
                forward,
                atol=1e-12,
            )

    def test_hllc_resolves_contacts_and_shear_exactly(self):
        left = np.array([[1.0], [0.0], [3.0], [2.0]])
        right = np.array([[0.125], [0.0], [-1.0], [2.0]])
        g = np.array([1.4])
        flux = hllc_flux(left, right, g, g, 0)
        np.testing.assert_allclose(flux[:, 0], [0, 2, 0, 0], atol=1e-14)
        self.assertGreater(abs(rusanov_flux(left, right, g, g, 0)[0, 0]), 0.1)

    def test_supersonic_upwinding(self):
        left, right, gl, gr = random_faces(2)
        left[1] = right[1] = 20.0
        np.testing.assert_allclose(
            hllc_flux(left, right, gl, gr, 0),
            hllc_flux(left, left, gl, gl, 0),
            rtol=1e-14,
        )

    def test_unknown_flux_is_rejected(self):
        with self.assertRaises(ValueError):
            flux_function("roe")

    def test_workers_and_blocks_do_not_change_results(self):
        for name in ("rde_chamber_2d", "ignition_3d"):
            n = [48, 40] if name.endswith("2d") else [16, 12, 10]
            reference = Simulation.preset(name, n).run(step_limit=3)
            with patch("cfdSolver.torchFiniteVolume.BLOCK_CELLS", 300):
                blocked = Simulation.preset(name, n).run(step_limit=3)
                threaded = Simulation.preset(name, n, workers=3)
                threaded.run(step_limit=3)
                threaded.close()
            np.testing.assert_array_equal(threaded.state, blocked.state)
            np.testing.assert_array_equal(threaded.lam, blocked.lam)
            np.testing.assert_array_equal(
                threaded.boundary_integral, blocked.boundary_integral
            )
            np.testing.assert_array_equal(reference.state, blocked.state)


class KernelTests(unittest.TestCase):
    def test_every_preset_runs_and_balances(self):
        meshes = {1: [60], 2: [16, 16], 3: [8, 8, 8]}
        for name in preset_names():
            preset = get_preset(name)
            for flux in FLUXES:
                with self.subTest(name=name, flux=flux):
                    s = Simulation.preset(
                        name, meshes[preset["dimension"]], flux=flux
                    )
                    s.run(step_limit=40 if preset["reactive"] else None)
                    self.assertTrue(preset["reactive"] or s.completed)
                    self.assertTrue(physical_state(s.state))
                    scale = np.max(np.abs(s.initial_integral))
                    scale += np.max(np.abs(s.source_integral))
                    self.assertLess(
                        np.max(np.abs(s.balance_residual)) / scale, 1e-12
                    )

    def test_hllc_is_more_accurate_on_exact_riemann_problems(self):
        for name in (
            "sod_standard",
            "rarefaction_wave",
            "strong_shock",
            "toro_test4",
        ):
            errors = {}
            for flux in FLUXES:
                s = Simulation.preset(name, [150], flux=flux)
                s.run()
                errors[flux] = riemann_errors(s, name)["density"]["l1"]
            with self.subTest(name=name, errors=errors):
                self.assertLess(errors["hllc"], errors["rusanov"] * 1.02)
                if name == "sod_standard":
                    self.assertLess(errors["hllc"], 0.0045)

    def test_every_limiter_completes_strong_problems(self):
        for limiter in LIMITERS:
            for name in ("strong_shock", "rarefaction_wave"):
                s = Simulation.preset(name, [60], limiter=limiter)
                s.run()
                self.assertTrue(s.completed, (limiter, name))
                self.assertTrue(physical_state(s.state))

    def test_sod_is_the_same_along_every_axis(self):
        profiles = []
        for axis, name in enumerate(("sod_x_3d", "sod_y_3d", "sod_z_3d")):
            counts = [4, 4, 4]
            counts[axis] = 32
            s = Simulation.preset(name, counts)
            s.run()
            rho = np.moveaxis(s.state[0], 2 - axis, 0).reshape(32, -1)
            np.testing.assert_allclose(np.ptp(rho, axis=1), 0, atol=1e-13)
            profiles.append(rho[:, 0])
        np.testing.assert_allclose(profiles[1], profiles[0], atol=1e-13)
        np.testing.assert_allclose(profiles[2], profiles[0], atol=1e-13)
        x = (np.arange(32) + 0.5) / 32
        exact = exact_riemann(x, t=s.time)[0]
        self.assertLess(np.mean(np.abs(profiles[0] - exact)), 0.015)

    def test_explosion_symmetry_for_every_limiter(self):
        for limiter in LIMITERS:
            s = Simulation.preset(
                "explosion_3d", [8, 8, 8], limiter=limiter, t_end=0.02
            )
            s.run()
            rho = s.state[0]
            for axis in range(3):
                np.testing.assert_allclose(
                    rho, np.flip(rho, axis), atol=1e-13
                )
            np.testing.assert_allclose(
                rho, np.transpose(rho, (2, 0, 1)), atol=1e-13
            )

    def test_uniform_flow_is_preserved(self):
        for dim in (1, 2, 3):
            p = np.ones((dim + 2, *([6] * dim)))
            p[1:-1] = 0.3
            s = Simulation(
                p, [1.0] * dim, t_end=0.2, boundaries=["periodic"] * dim
            )
            start = s.state.copy()
            s.run()
            np.testing.assert_allclose(s.state, start, atol=1e-13)

    def test_periodic_species_and_induction_are_conserved(self):
        for dim in (1, 2, 3):
            n = [12, 8, 6][:dim]
            p = np.ones((dim + 2, *n[::-1]))
            p[1:-1] = 0.5
            x = (np.arange(n[0]) + 0.5) / n[0]
            q = np.broadcast_to(0.5 + 0.4 * np.sin(2 * np.pi * x), n[::-1])
            s = Simulation(
                p,
                [1.0] * dim,
                t_end=0.2,
                boundaries=["periodic"] * dim,
                reactive=True,
                kinetic_model="znd",
                lambda_init=q,
                beta_init=q,
            )
            before = [(s.state[0] * q).sum() for q in (s.lam, s.beta)]
            s.run()
            after = [(s.state[0] * q).sum() for q in (s.lam, s.beta)]
            np.testing.assert_allclose(after, before, rtol=1e-12)

    def test_walls_conserve_mass_and_energy(self):
        s = Simulation.preset("implosion_2d", [16, 16])
        s.run()
        np.testing.assert_allclose(
            s.integral[[0, -1]], s.initial_integral[[0, -1]], rtol=1e-13
        )

    def test_smooth_wave_convergence_with_both_fluxes(self):
        def average(n, shift):
            x = np.linspace(0, 1, n + 1)
            c = -np.cos(2 * np.pi * (x - shift)) / (2 * np.pi)
            return 1 + 0.1 * np.diff(c) * n

        for flux in FLUXES:
            errors = []
            for n in (32, 64, 128):
                p = np.ones((3, n))
                p[0] = average(n, 0.0)
                s = Simulation(
                    p, [1.0], t_end=0.25, boundaries=["periodic"], flux=flux
                )
                s.run()
                errors.append(np.mean(np.abs(s.state[0] - average(n, 0.25))))
            orders = np.log2(np.array(errors[:-1]) / errors[1:])
            self.assertTrue(np.all(orders > 1.6), (flux, orders))

    def test_step_limit_failure_leaves_session_unchanged(self):
        s = Simulation.preset("sod_standard", [20], max_steps=2)
        s.run(step_limit=2)
        before = copy.deepcopy(s.state)
        with self.assertRaises(RuntimeError):
            s.step()
        np.testing.assert_array_equal(s.state, before)
        self.assertEqual(s.steps, 2)

    def test_exit_thrust_integrates_the_exit_layer(self):
        p = np.ones((4, 5, 8))
        p[0], p[1], p[2], p[3] = 2.0, 0.0, 30.0, 150000.0
        s = Simulation(p, [0.5, 1.0], t_end=1e-4)
        self.assertAlmostEqual(
            exit_thrust(s, "y_max", 100000.0), 0.5 * (1800 + 50000), places=6
        )
        with self.assertRaises(ValueError):
            exit_thrust(s, "z_max")

    def test_exact_riemann_validation(self):
        for options in (
            dict(gamma=1.0),
            dict(rho_l=-1.0),
            dict(u_l=-20.0, u_r=20.0),
            dict(t=-1.0),
        ):
            with self.assertRaises(ValueError):
                exact_riemann(np.linspace(0, 1, 4), **options)
        self.assertEqual(exact_riemann(np.array([0, 1]))[0].dtype, float)

    def test_invalid_sessions(self):
        p = np.ones((3, 8))
        p[1] = 0
        for options in (
            dict(cfl=0.0),
            dict(cfl=0.6),
            dict(gamma=1.0),
            dict(t_end=-1.0),
            dict(limiter="none"),
            dict(flux="roe"),
            dict(max_steps=0),
            dict(kinetic_model="other"),
            dict(lambda_init=np.ones(8)),
            dict(boundaries=["Open"]),
            dict(workers=0),
            dict(reactive=True, beta_init=np.ones(8)),
            dict(reactive=True, lambda_init=np.full(8, 2.0)),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Simulation(p, [1.0], **{"t_end": 0.1, **options})
        with self.assertRaises(ValueError):
            Simulation(-p, [1.0], t_end=0.1)
        with self.assertRaises(KeyError):
            Simulation.preset("missing")


if __name__ == "__main__":
    unittest.main()

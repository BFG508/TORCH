"""Limits on allocations and on the time step."""

import copy
import gc
import tracemalloc
import unittest

import numpy as np

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

from cfdSolver import Simulation
from cfdSolver.torchFiniteVolume import cfl_dt


class PerformanceContracts(unittest.TestCase):
    def test_session_memory_does_not_grow_with_step_history(self):
        p = np.ones((4, 12, 16))
        p[1:-1] = 0.2
        s = Simulation(
            p,
            [1, 1],
            t_end=10,
            boundaries={"x_min": "wall", "x_max": "wall"},
        )
        s.run(step_limit=2)
        peaks = []
        for steps in (2, 30):
            session = copy.deepcopy(s)
            gc.collect()
            tracemalloc.start()
            try:
                session.run(step_limit=steps)
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        self.assertLess(peaks[1], 1.4 * peaks[0], peaks)

    def test_cfl_includes_prescribed_hot_reactive_inlet(self):
        p = np.ones((4, 8, 12))
        p[1:-1] = 0
        s = Simulation(
            p,
            [1, 1],
            t_end=0.1,
            reactive=True,
            boundaries={
                "x_min": dict(
                    type="inflow",
                    primitive=[1, 100, 0, 1e6],
                    **{"lambda": 0.0},
                )
            },
        )
        gas = s.config["chemistry"]
        gamma_inlet = gas["gamma_product"]
        expected_rate = (100 + np.sqrt(gamma_inlet * 1e6)) * 12 + np.sqrt(
            gas["gamma_reactant"]
        ) * 8
        self.assertAlmostEqual(
            cfl_dt(s.state, s.lam, s.config, s.metrics),
            0.4 / expected_rate,
            places=16,
        )


if __name__ == "__main__":
    unittest.main()

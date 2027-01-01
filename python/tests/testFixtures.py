"""Agreement with the shared reference data in ``fixtures/``."""

import json
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from . import _bootstrap
else:
    import _bootstrap
from cfdSolver import Simulation
from cfdSolver.torchCase import build_session

ROOT = Path(__file__).resolve().parents[2]


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = json.loads((ROOT / "fixtures/cases.json").read_text())
        cls.records = {record["name"]: record for record in records}

    def compare(self, session, expected):
        self.assertEqual(session.steps, expected["steps"])
        np.testing.assert_allclose(session.time, expected["time"], rtol=1e-12)
        if "leaves" in expected:
            np.testing.assert_array_equal(
                session.mesh.keys, expected["leaves"]
            )
        state = np.array(expected["state"])
        scale = np.maximum(
            np.max(np.abs(state), axis=1), 1e-3 * np.max(np.abs(state))
        )
        error = np.abs(session.state.reshape(state.shape) - state)
        self.assertLess(np.max(error / scale[:, None]), 1e-11)
        fractions = [
            q for q in (session.lam, session.beta) if q is not None
        ]
        self.assertEqual(len(fractions), len(expected["fractions"]))
        for actual, reference in zip(fractions, expected["fractions"]):
            np.testing.assert_allclose(actual.ravel(), reference, atol=1e-10)
        scale = np.maximum(np.abs(session.initial_integral), 1)
        for actual, key in (
            (session.boundary_integral, "outward_flux"),
            (session.source_integral, "sources"),
        ):
            error = np.abs(actual - expected[key]) / scale
            self.assertLess(np.max(error), 1e-10)

    def test_cases_reproduce_the_expected_states(self):
        for name, record in self.records.items():
            with self.subTest(case=name):
                session = build_session(record["input"])
                session.run(step_limit=3)
                self.compare(session, record["stages"][0])

    def test_checkpoints_of_every_implementation_continue(self):
        files = sorted((ROOT / "fixtures/checkpoints").glob("*.h5"))
        self.assertEqual(
            {path.name.split("_")[0] for path in files},
            {"python", "matlab", "rust"},
        )
        for path in files:
            with self.subTest(file=path.name):
                name = path.stem.split("_", 1)[1]
                stages = self.records[name]["stages"]
                session = Simulation.load(path)
                self.compare(session, stages[0])
                session.run(step_limit=3)
                self.compare(session, stages[1])

    def test_preset_catalog_is_the_specified_one(self):
        self.assertEqual(
            (ROOT / "python/cfdSolver/presets.json").read_bytes(),
            (ROOT / "spec/presets.json").read_bytes(),
        )
        self.assertEqual(
            (ROOT / "python/cfdSolver/mixtures.json").read_bytes(),
            (ROOT / "spec/mixtures.json").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()

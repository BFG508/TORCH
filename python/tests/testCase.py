"""Portable cases, presets, reports, figures and the command line."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

from cfdSolver import Simulation, get_preset, preset_names
from cfdSolver.torchCase import build_session, run_case, validate_case
from desktop.model import case_from_spec, create_session, defaults

ROOT = Path(__file__).resolve().parents[2]


class CaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def cli(self, command):
        return subprocess.run(
            [sys.executable, str(ROOT / "python/torchCli.py")]
            + command.split(),
            capture_output=True,
            text=True,
        )

    def test_catalog_contract(self):
        names = preset_names()
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            preset = get_preset(name)
            d = preset["dimension"]
            self.assertEqual(len(preset["cells"]), d)
            self.assertEqual(len(preset["background"]["velocity"]), d)

    def test_adaptive_defaults_need_no_options(self):
        case = dict(preset="explosion_2d", cells=[8, 8])
        for adaptive in (True, {}):
            session = build_session(dict(case, adaptive=adaptive))
            self.assertEqual(session.config["amr"]["max_level"], 2)
        session = build_session(dict(case, adaptive=False))
        self.assertNotIn("amr", session.config)

    def test_case_equals_api_and_reports(self):
        prefix = str(self.folder / "run.v1")
        session, report = run_case(
            dict(
                preset="sod_standard",
                cells=[40],
                t_end=0.1,
                outputs=dict(
                    csv=prefix + ".csv",
                    report=prefix + ".json",
                    figure=prefix,
                    field="Density",
                ),
                diagnostics=dict(riemann=True),
            )
        )
        expected = Simulation.preset("sod_standard", [40], t_end=0.1)
        expected.run()
        np.testing.assert_array_equal(session.state, expected.state)
        data = np.genfromtxt(prefix + ".csv", delimiter=",", names=True)
        np.testing.assert_array_equal(data["rho"], session.state[0])
        saved = json.loads(Path(prefix + ".json").read_text())
        self.assertEqual(saved["steps"], session.steps)
        self.assertIn("density", report["riemann_errors"])
        for suffix in (".png", ".svg"):
            self.assertTrue(Path(prefix + suffix).is_file())

    def test_desktop_and_exported_case_build_the_same_session(self):
        for dim, geometry in (
            (1, "cartesian"),
            (2, "annular"),
            (3, "spherical"),
        ):
            spec = defaults(dim, geometry)
            spec["counts"] = [8, 6, 4][:dim]
            case = json.loads(json.dumps(case_from_spec(spec)))
            np.testing.assert_array_equal(
                build_session(case).state, create_session(spec).state
            )

    def test_invalid_cases(self):
        for case in (
            {},
            dict(preset="sod_standard", template=dict(name="uniform")),
            dict(preset="sod_standard", unknown=1),
            dict(preset="sod_standard", version=9),
            dict(preset="sod_standard", flux="roe"),
            dict(preset="sod_standard", outputs=dict(movie="x")),
            dict(template=dict(name="uniform")),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_case(case)

    def test_cli_overrides_case_file_and_rejects_bad_input(self):
        path = self.folder / "case.json"
        path.write_text(json.dumps(dict(preset="sod_standard", cells=[20])))
        report = self.folder / "r.json"
        result = self.cli(
            f"--case {path} --cells 30 --flux rusanov --t-end 0.02 "
            f"--boundary x_min=wall --report {report}"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(report.read_text())["config"]
        self.assertEqual(config["counts_xyz"], [30])
        self.assertEqual(config["flux"], "rusanov")
        self.assertEqual(config["face_boundaries"][0]["type"], "wall")
        for bad in ("--cells 4 4", "--amr-order 1"):
            self.assertEqual(
                self.cli("--preset sod_standard " + bad).returncode, 2
            )

    def test_cli_study_and_thrust(self):
        result = self.cli("--preset sod_standard --study 25 50")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(result.stdout)["results"]
        self.assertGreater(rows[1]["observed_order_l1"], 0.6)
        result = self.cli(
            "--preset rde_chamber_2d --cells 10 10 --stop-after-steps 2 "
            "--exit-face y_max --kinetic-model znd"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exit thrust", result.stdout)


if __name__ == "__main__":
    unittest.main()

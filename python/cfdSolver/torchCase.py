"""Language-neutral case files: build, run and report a simulation.

A case is a JSON object described in ``spec/case.md``. The MATLAB
function ``torchRun`` and the Rust program ``torch-rs`` run the same
files and write the same outputs.
"""

import json
import time
from pathlib import Path

import numpy as np

from .torchChemistry import mixture_names
from .torchPhysics import FLUXES, KINETIC_MODELS, LIMITERS

CASE_FORMAT = "TORCH case"
CASE_VERSION = 1
SESSION_KEYS = (
    "t_end",
    "cfl",
    "gamma",
    "limiter",
    "flux",
    "reactive",
    "kinetic_model",
    "mixture",
    "chemistry",
    "max_steps",
    "geometry",
    "origins",
    "workers",
)
CASE_KEYS = {
    "format",
    "version",
    "preset",
    "template",
    "restart",
    "dimension",
    "cells",
    "lengths",
    "boundaries",
    "lambda",
    "beta",
    "adaptive",
    "stop_after_steps",
    "outputs",
    "diagnostics",
} | set(SESSION_KEYS)
OUTPUT_KEYS = {
    "checkpoint",
    "checkpoint_every",
    "series",
    "output_every",
    "formats",
    "csv",
    "report",
    "vtk",
    "xdmf",
    "figure",
    "field",
    "slice_axis",
    "slice_index",
    "probes",
    "probes_csv",
}
DIAGNOSTIC_KEYS = {"riemann", "exit_face", "ambient_pressure"}


def load_case(path):
    """Read and validate a case file."""
    case = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_case(case)


def validate_case(case):
    """Check keys and the choice of initial data; return a copy."""
    if not isinstance(case, dict):
        raise ValueError("A case must be a JSON object")
    case = json.loads(json.dumps(case))
    unknown = set(case) - CASE_KEYS
    if unknown:
        raise ValueError(f"Unknown case keys {sorted(unknown)}")
    if case.get("format", CASE_FORMAT) != CASE_FORMAT or case.get(
        "version", CASE_VERSION
    ) != CASE_VERSION:
        raise ValueError("Unsupported case format or version")
    sources = [k for k in ("preset", "template", "restart") if case.get(k)]
    if len(sources) != 1:
        raise ValueError("Give exactly one of preset, template or restart")
    if case.get("template") and not case.get("cells"):
        raise ValueError("Template cases need cells")
    for key, allowed in (
        ("limiter", LIMITERS),
        ("flux", FLUXES),
        ("kinetic_model", KINETIC_MODELS),
        ("mixture", mixture_names()),
    ):
        if key in case and case[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    for key, allowed in (
        ("outputs", OUTPUT_KEYS),
        ("diagnostics", DIAGNOSTIC_KEYS),
    ):
        extra = set(case.get(key) or {}) - allowed
        if extra:
            raise ValueError(f"Unknown {key} keys {sorted(extra)}")
    return case


def _fraction(value, counts):
    if value is None:
        return None
    return np.full(list(counts)[::-1], float(value))


def build_session(case):
    """Create (or restart) the session a case describes."""
    from .torchPresets import get_preset, template_primitive
    from .torchSession import Simulation

    case = validate_case(case)
    options = {k: case[k] for k in SESSION_KEYS if k in case}
    if case.get("restart"):
        allowed = {"t_end", "workers"}
        if set(options) - allowed:
            raise ValueError(
                "A restart keeps its saved configuration; only t_end and "
                "workers may change"
            )
        session = Simulation.load(case["restart"], t_end=case.get("t_end"))
        session.set_workers(case.get("workers", 1))
        return session
    if case.get("boundaries") is not None:
        options["boundaries"] = case["boundaries"]
    if case.get("preset"):
        preset = get_preset(case["preset"])
        counts = case.get("cells") or preset["cells"]
        reactive = options.get("reactive", preset["reactive"])
        if reactive:
            options["lambda_init"] = _fraction(case.get("lambda"), counts)
            if options.get("kinetic_model") == "znd":
                options["beta_init"] = _fraction(case.get("beta"), counts)
        session = Simulation.preset(
            case["preset"], counts, lengths=case.get("lengths"), **options
        )
    else:
        template = dict(case["template"])
        name = template.pop("name")
        counts = list(case["cells"])
        dim = len(counts)
        config = dict(
            dimension=dim,
            geometry=case.get("geometry", "cartesian"),
            counts_xyz=counts,
            lengths_xyz=list(case.get("lengths") or [1.0] * dim),
            origins_xyz=list(case.get("origins") or [0.0] * dim),
        )
        p = template_primitive(name, config, **template)
        options.setdefault("t_end", 1e-4)
        if options.get("reactive"):
            options["lambda_init"] = _fraction(case.get("lambda"), counts)
            if options.get("kinetic_model") == "znd":
                options["beta_init"] = _fraction(case.get("beta"), counts)
        session = Simulation(p, config["lengths_xyz"], **options)
    settings = case.get("adaptive", False)
    if settings is not None and settings is not False:
        settings = {} if settings is True else dict(settings)
        adaptive = session.to_adaptive(**settings)
        session.close()
        session = adaptive
    return session


def case_report(session, case, wall_time=None):
    """Diagnostics of a finished or paused case as a JSON-ready dict."""
    from .torchAnalysis import conservation_report, exit_thrust, riemann_errors
    from .torchIO import _json

    diagnostics = case.get("diagnostics") or {}
    report = dict(
        format="TORCH report",
        version=1,
        implementation="python",
        case=case,
        config=json.loads(_json(session.config)),
        time=float(session.time),
        steps=int(session.steps),
        completed=bool(session.completed),
        run_id=session.run_id,
        conservation=conservation_report(session),
    )
    if hasattr(session, "mesh"):
        report["leaves"] = int(len(session.mesh.keys))
        report["budget_limited"] = bool(session.budget_limited)
    if wall_time is not None:
        report["wall_time_s"] = float(wall_time)
    if diagnostics.get("riemann"):
        report["riemann_errors"] = riemann_errors(session, case["preset"])
    if diagnostics.get("exit_face"):
        report["exit_thrust"] = dict(
            face=diagnostics["exit_face"],
            ambient_pressure=diagnostics.get("ambient_pressure", 101325.0),
            value=exit_thrust(
                session,
                diagnostics["exit_face"],
                diagnostics.get("ambient_pressure", 101325.0),
            ),
        )
    return report


def write_outputs(session, case, report):
    """Write the final files a case requests."""
    from .torchIO import write_csv, write_vtk, write_xdmf

    outputs = case.get("outputs") or {}
    written = {}
    if outputs.get("probes_csv") and outputs.get("probes"):
        written["probes_csv"] = str(outputs["probes_csv"])
    if outputs.get("csv"):
        written["csv"] = write_csv(outputs["csv"], session)
    if outputs.get("vtk"):
        written["vtk"] = write_vtk(outputs["vtk"], session)
    if outputs.get("xdmf"):
        written["xdmf"] = write_xdmf(outputs["xdmf"], session)
    if outputs.get("figure"):
        from .torchPlot import save_figure

        reference = None
        if (case.get("diagnostics") or {}).get("riemann"):
            from .torchAnalysis import riemann_reference

            c = session.config
            dense = np.linspace(
                c["origins_xyz"][0],
                c["origins_xyz"][0] + c["lengths_xyz"][0],
                1000,
            )
            reference = case["preset"], dense
        written["figure"] = save_figure(
            outputs["figure"],
            session,
            field=outputs.get("field", "Pressure"),
            normal="xyz".index(outputs.get("slice_axis", "z")),
            index=outputs.get("slice_index"),
            riemann=reference,
        )
    if outputs.get("report"):
        path = Path(outputs["report"])
        path.parent.mkdir(parents=True, exist_ok=True)
        report = dict(report, outputs=written)
        path.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        written["report"] = str(path)
    return written


def run_case(case, callback=None):
    """Build, run and report a case; return ``(session, report)``."""
    case = validate_case(case)
    outputs = case.get("outputs") or {}
    from .torchAnalysis import Probes
    from .torchDetonation import detonation_report

    session = build_session(case)
    start = time.perf_counter()
    try:
        detonation = detonation_report(session)
        probes = (
            Probes(session, outputs["probes"])
            if outputs.get("probes")
            else None
        )

        def observe(current):
            if probes:
                probes.record(current)
            if callback is not None:
                callback(current)

        session.run(
            step_limit=case.get("stop_after_steps"),
            checkpoint=outputs.get("checkpoint"),
            checkpoint_every=outputs.get("checkpoint_every", 0),
            output_prefix=outputs.get("series"),
            output_every=outputs.get("output_every", 1),
            formats=tuple(outputs.get("formats", ("vtk", "xdmf"))),
            callback=observe,
        )
        report = case_report(session, case, time.perf_counter() - start)
        if detonation:
            report["detonation"] = detonation
        if probes:
            report["probes"] = probes.report()
            if outputs.get("probes_csv"):
                probes.write(outputs["probes_csv"])
        report["outputs"] = write_outputs(session, case, report)
    except BaseException:
        session.close()
        raise
    return session, report

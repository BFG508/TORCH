"""TORCH command line: run a preset, template, restart or case file.

Examples::

    python python/torchCli.py --preset sod_standard --riemann \
        --csv out/sod.csv --report out/sod.json --figure out/sod
    python python/torchCli.py --preset explosion_2d --cells 80 80 \
        --flux rusanov --vtk out/explosion.vtr
    python python/torchCli.py --template radial_blast \
        --geometry annular --cells 64 32 --origins 0.5 0 \
        --lengths 0.5 6.283185307179586
    python python/torchCli.py --case case.json
    python python/torchCli.py --restart out/run.h5 --t-end 0.4

Command-line values override the matching entries of ``--case``.
"""

import argparse
import json
import sys

from cfdSolver.torchAdaptiveGeometry import DEFAULTS as AMR_DEFAULTS
from cfdSolver.torchAnalysis import convergence_study
from cfdSolver.torchCase import load_case, run_case, validate_case
from cfdSolver.torchChemistry import mixture_names
from cfdSolver.torchPhysics import FLUXES, KINETIC_MODELS, LIMITERS
from cfdSolver.torchPresets import TEMPLATES, preset_names


def _face(text):
    face, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError("Use FACE=TYPE, e.g. x_min=wall")
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    return face, value


def parser():
    p = argparse.ArgumentParser(
        prog="torchCli",
        description=(
            "TORCH finite-volume Euler solver (1D/2D/3D, HLLC/Rusanov, "
            "Arrhenius/ZND, AMR)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Presets: " + ", ".join(preset_names()),
    )
    source = p.add_argument_group("initial data")
    source.add_argument("--case", help="JSON case file (spec/case.md)")
    source.add_argument("--preset", choices=preset_names())
    source.add_argument("--template", choices=TEMPLATES)
    source.add_argument("--restart", help="checkpoint to continue")
    source.add_argument("--density", type=float, help="template density")
    source.add_argument("--pressure", type=float, help="template pressure")
    source.add_argument(
        "--velocity", type=float, nargs="+", help="template velocities"
    )
    source.add_argument(
        "--rotation", type=float, help="template rotation rate [rad/s]"
    )
    mesh = p.add_argument_group("mesh and boundaries")
    mesh.add_argument("--cells", type=int, nargs="+")
    mesh.add_argument("--lengths", type=float, nargs="+")
    mesh.add_argument("--origins", type=float, nargs="+")
    mesh.add_argument(
        "--geometry",
        choices=("cartesian", "cylindrical", "annular", "spherical"),
    )
    mesh.add_argument(
        "--boundary",
        type=_face,
        action="append",
        metavar="FACE=TYPE",
        help="per-face condition, e.g. x_min=wall or a JSON object",
    )
    numerics = p.add_argument_group("physics and numerics")
    numerics.add_argument("--t-end", type=float)
    numerics.add_argument("--cfl", type=float)
    numerics.add_argument("--gamma", type=float)
    numerics.add_argument("--limiter", choices=LIMITERS)
    numerics.add_argument("--flux", choices=FLUXES)
    numerics.add_argument(
        "--reactive", action=argparse.BooleanOptionalAction, default=None
    )
    numerics.add_argument("--kinetic-model", choices=KINETIC_MODELS)
    numerics.add_argument("--mixture", choices=mixture_names())
    numerics.add_argument(
        "--chemistry",
        type=json.loads,
        metavar="JSON",
        help="mixture parameters to change, e.g. '{\"heat_release\": 1e7}'",
    )
    numerics.add_argument("--lambda", dest="lam", type=float)
    numerics.add_argument("--beta", type=float)
    numerics.add_argument("--max-steps", type=int)
    numerics.add_argument("--workers", type=int)
    amr = p.add_argument_group("adaptive mesh")
    amr.add_argument("--adaptive", action="store_true")
    for key, value in AMR_DEFAULTS.items():
        amr.add_argument(
            "--amr-" + key.replace("_", "-"),
            dest="amr_" + key,
            type=type(value),
        )
    run = p.add_argument_group("run control and outputs")
    run.add_argument("--stop-after-steps", type=int)
    run.add_argument("--checkpoint")
    run.add_argument("--checkpoint-every", type=int)
    run.add_argument("--series", help="temporal output prefix")
    run.add_argument("--output-every", type=int)
    run.add_argument("--formats", nargs="+", choices=("vtk", "xdmf"))
    run.add_argument("--csv")
    run.add_argument("--report", help="JSON report")
    run.add_argument("--vtk")
    run.add_argument("--xdmf")
    run.add_argument("--figure", help="PNG/SVG prefix")
    run.add_argument("--field", default=None)
    run.add_argument("--slice-axis", choices=("x", "y", "z"))
    run.add_argument("--slice-index", type=int)
    run.add_argument(
        "--probe",
        dest="probes",
        type=float,
        nargs="+",
        action="append",
        metavar="X",
        help="coordinates of a pressure probe; repeat for more points",
    )
    run.add_argument("--probes-csv", help="time histories of the probes")
    diag = p.add_argument_group("diagnostics")
    diag.add_argument(
        "--riemann",
        action="store_true",
        help="compare a 1D Riemann preset with its exact solution",
    )
    diag.add_argument("--exit-face", help="face for the thrust diagnostic")
    diag.add_argument("--ambient-pressure", type=float)
    diag.add_argument(
        "--study",
        type=int,
        nargs="+",
        metavar="CELLS",
        help="convergence study of a 1D Riemann preset on these meshes",
    )
    return p


def case_from_args(args):
    case = load_case(args.case) if args.case else {}
    for key in ("preset", "template", "restart"):
        if getattr(args, key):
            for other in ("preset", "template", "restart"):
                case.pop(other, None)
            case[key] = getattr(args, key)
    if args.template:
        case["template"] = {"name": args.template}
    if isinstance(case.get("template"), dict):
        for key, name in (
            ("density", "density"),
            ("pressure", "pressure"),
            ("velocity", "velocities"),
            ("rotation", "rotation"),
        ):
            if getattr(args, key) is not None:
                case["template"][name] = getattr(args, key)
    direct = dict(
        cells=args.cells,
        lengths=args.lengths,
        origins=args.origins,
        geometry=args.geometry,
        t_end=args.t_end,
        cfl=args.cfl,
        gamma=args.gamma,
        limiter=args.limiter,
        flux=args.flux,
        reactive=args.reactive,
        kinetic_model=args.kinetic_model,
        mixture=args.mixture,
        chemistry=args.chemistry,
        max_steps=args.max_steps,
        workers=args.workers,
        stop_after_steps=args.stop_after_steps,
    )
    direct["lambda"] = args.lam
    direct["beta"] = args.beta
    case.update({k: v for k, v in direct.items() if v is not None})
    if args.boundary:
        faces = dict(case.get("boundaries") or {})
        faces.update(dict(args.boundary))
        case["boundaries"] = faces
    amr = {
        key: getattr(args, "amr_" + key)
        for key in AMR_DEFAULTS
        if getattr(args, "amr_" + key) is not None
    }
    if amr and not (args.adaptive or case.get("adaptive")):
        raise ValueError("--amr-* options require --adaptive")
    if args.adaptive or amr:
        settings = case.get("adaptive")
        settings = dict(settings) if isinstance(settings, dict) else {}
        settings.update(amr)
        case["adaptive"] = settings
    outputs = dict(case.get("outputs") or {})
    for key in (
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
    ):
        value = getattr(args, key)
        if value is not None:
            outputs[key] = value
    if outputs:
        case["outputs"] = outputs
    diagnostics = dict(case.get("diagnostics") or {})
    if args.riemann:
        diagnostics["riemann"] = True
    if args.exit_face:
        diagnostics["exit_face"] = args.exit_face
    if args.ambient_pressure is not None:
        diagnostics["ambient_pressure"] = args.ambient_pressure
    if diagnostics:
        case["diagnostics"] = diagnostics
    return validate_case(case)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.study:
            if not args.preset:
                raise ValueError("--study needs a 1D Riemann --preset")
            options = {
                k: v
                for k, v in dict(
                    flux=args.flux, limiter=args.limiter, cfl=args.cfl
                ).items()
                if v is not None
            }
            result = convergence_study(args.preset, args.study, **options)
            text = json.dumps(result, indent=2)
            if args.report:
                with open(args.report, "w", encoding="utf-8") as handle:
                    handle.write(text)
            print(text)
            return 0
        case = case_from_args(args)
        session, report = run_case(case)
        session.close()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"torchCli: error: {exc}", file=sys.stderr)
        return 2
    residual = max(abs(v) for v in report["conservation"]["residual"])
    print(
        f"t={report['time']:.6g} s, steps={report['steps']}, "
        f"completed={report['completed']}, "
        f"max balance residual={residual:.3e}"
    )
    if "riemann_errors" in report:
        print(
            "density L1 error vs exact Riemann: "
            f"{report['riemann_errors']['density']['l1']:.6e}"
        )
    if "exit_thrust" in report:
        print(f"exit thrust: {report['exit_thrust']['value']:.6g}")
    if "detonation" in report:
        ideal = report["detonation"]
        cells = ideal["cells_per_half_reaction"]
        print(
            f"ideal detonation: speed={ideal['speed']:.6g}, "
            f"pressure={ideal['pressure']:.6g}, "
            f"half-reaction length={ideal['half_reaction_length']:.4g} "
            f"({cells:.3g} cells)"
        )
        if cells < 4.99:
            print(
                "torchCli: warning: the mesh does not resolve the reaction "
                "zone; use at least 5 cells per half-reaction length",
                file=sys.stderr,
            )
    for speed in report.get("probes", {}).get("wave_speed", []):
        print("wave speed between probes: " + (
            "no arrival" if speed is None else f"{speed:.6g}"
        ))
    for kind, path in report.get("outputs", {}).items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

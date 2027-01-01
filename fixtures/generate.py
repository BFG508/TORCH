"""Regenerate the reference data that every TORCH implementation checks.

    python fixtures/generate.py

Run it only after an intended numerical change, and review the diff.
``cases.json`` holds portable cases with their expected results; the
files in ``checkpoints`` are the same cases paused at their first stage.
See ``fixtures/README.md``.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "python"))

from cfdSolver.torchCase import build_session  # noqa: E402
from cfdSolver.torchPhysics import LIMITERS  # noqa: E402
from cfdSolver.torchPresets import get_preset, preset_names  # noqa: E402

CELLS = {1: [24], 2: [8, 6], 3: [6, 5, 4]}
DOMAINS = {
    # geometry, dimension: lengths, origins
    ("cylindrical", 1): ([1.0], [0.0]),
    ("cylindrical", 2): ([1.0, 1.0], [0.0, 0.0]),
    ("cylindrical", 3): ([0.5, 6.283185307179586, 1.0], [0.5, 0.0, 0.0]),
    ("annular", 2): ([0.5, 6.283185307179586], [0.5, 0.0]),
    ("annular", 3): ([0.5, 1.0, 1.0], [0.5, 0.0, 0.0]),
    ("spherical", 1): ([1.0], [0.0]),
    ("spherical", 2): ([1.0, 3.141592653589793], [0.0, 0.0]),
    ("spherical", 3): ([0.5, 1.0, 1.0], [0.5, 0.6, 0.0]),
}


def cases():
    for k, name in enumerate(preset_names()):
        flux = ("hllc", "rusanov")[k % 2]
        cells = CELLS[get_preset(name)["dimension"]]
        yield name, dict(preset=name, cells=cells, flux=flux)
    for limiter in LIMITERS:
        yield "limiter_" + limiter, dict(
            preset="riemann_quadrant_2d", cells=[10, 8], limiter=limiter
        )
    for (geometry, dimension), (lengths, origins) in DOMAINS.items():
        yield f"{geometry}_{dimension}d", dict(
            template=dict(name="radial_blast", rotation=0),
            geometry=geometry,
            cells=CELLS[dimension],
            lengths=lengths,
            origins=origins,
            reactive=dimension == 2,
            t_end=1e-3,
        )
    yield "rde_znd", dict(
        preset="rde_chamber_2d", cells=[8, 8], kinetic_model="znd", beta=0.5
    )
    state = [1.2, 30.0, 0.0, 101325.0]
    yield "open_duct", dict(
        template=dict(name="uniform", velocities=[20.0, 1.0]),
        cells=[8, 6],
        t_end=1e-2,
        boundaries=dict(
            x_min=dict(
                type="stagnation_inlet",
                total_pressure=160000.0,
                total_temperature=450.0,
            ),
            x_max=dict(type="pressure_outlet", pressure=90000.0),
            y_min=dict(type="inflow", primitive=[1.2, 0.0, 30.0, 101325.0]),
            y_max="wall",
        ),
    )
    yield "hot_inlet", dict(
        template=dict(name="uniform"),
        cells=[8, 6],
        t_end=1e-2,
        reactive=True,
        boundaries=dict(
            x_min={"type": "inflow", "primitive": state, "lambda": 0.25},
            y_min="periodic",
            y_max="periodic",
        ),
    )
    yield "adaptive_2d", dict(
        preset="explosion_2d", cells=[8, 8], adaptive=dict(max_level=2)
    )
    yield "adaptive_3d_znd", dict(
        preset="ignition_3d",
        cells=[4, 4, 4],
        t_end=1e-3,
        kinetic_model="znd",
        adaptive=dict(max_level=1),
    )
    yield "adaptive_annular_2d", dict(
        template=dict(name="radial_blast"),
        geometry="annular",
        cells=[8, 6],
        lengths=[0.5, 6.283185307179586],
        origins=[0.5, 0.0],
        t_end=1e-3,
        adaptive=dict(max_level=1, regrid_every=2),
    )


CHECKPOINTS = ("spherical_3d", "rde_znd", "adaptive_3d_znd")


def stage(session):
    """Flat state in checkpoint order with counters and balances."""
    result = dict(
        time=session.time,
        steps=session.steps,
        state=session.state.reshape(len(session.state), -1).tolist(),
        fractions=[
            q.ravel().tolist()
            for q in (session.lam, session.beta)
            if q is not None
        ],
        outward_flux=session.boundary_integral.tolist(),
        sources=session.source_integral.tolist(),
    )
    if hasattr(session, "mesh"):
        result["leaves"] = session.mesh.keys.tolist()
    return result


def main():
    records = []
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for name, case in cases():
        session = build_session(case)
        session.run(step_limit=3)
        stages = [stage(session)]
        if name in CHECKPOINTS:
            session.save(ROOT / "checkpoints" / f"python_{name}.h5")
            session.run(step_limit=3)
            stages.append(stage(session))
        records.append(dict(name=name, input=case, stages=stages))
    lines = ",\n".join(json.dumps(r, allow_nan=False) for r in records)
    (ROOT / "cases.json").write_text("[\n" + lines + "\n]\n")
    print(f"{len(records)} cases")


if __name__ == "__main__":
    main()

"""Serializable inputs for desktop sessions; no GUI dependency."""

from pathlib import Path
import json
import uuid

import numpy as np

from cfdSolver.torchBoundaries import face_keys, normalize_faces
from cfdSolver.torchChemistry import mixture_names
from cfdSolver.torchCase import build_session
from cfdSolver.torchGeometry import coordinates
from cfdSolver.torchPresets import (
    TEMPLATES,
    get_preset,
    preset_names,
)
from cfdSolver.torchBoundaries import azimuthal_axis

DEFAULT_PRESETS = {1: "sod_standard", 2: "explosion_2d", 3: "explosion_3d"}


def presets(dimension, geometry):
    """Initial conditions offered for the selected grid."""
    config = dict(dimension=dimension, geometry=geometry)
    templates = tuple(
        t
        for t in TEMPLATES
        if t != "rotating_equilibrium" or azimuthal_axis(config) is not None
    )
    if geometry == "cartesian":
        return preset_names(dimension) + templates
    return templates


def defaults(dimension=2, geometry="cartesian"):
    """Return interactive mesh sizes and valid coordinate domains."""
    lengths = [1.0] * dimension
    origins = [0.0] * dimension
    if geometry == "annular" or dimension == 3 and geometry != "cartesian":
        lengths[0], origins[0] = 0.5, 0.5
    if (
        geometry == "annular"
        and dimension >= 2
        or (geometry == "cylindrical" and dimension == 3)
    ):
        lengths[1] = 2 * np.pi
    if geometry == "spherical" and dimension >= 2:
        lengths[1] = np.pi if dimension == 2 else np.pi - 0.4
        origins[1] = 0.0 if dimension == 2 else 0.2
        if dimension == 3:
            lengths[2] = 2 * np.pi
    result = dict(
        dimension=dimension,
        geometry=geometry,
        counts={1: [100], 2: [40, 32], 3: [20, 16, 12]}[dimension],
        lengths=lengths,
        origins=origins,
        preset=(
            DEFAULT_PRESETS[dimension]
            if geometry == "cartesian"
            else "uniform"
        ),
        t_end=1e-4,
        cfl=0.4,
        gamma=1.4,
        limiter="VanLeer",
        flux="hllc",
        reactive=False,
        kinetic_model="arrhenius",
        mixture="h2_o2",
        chemistry={},
        density=1.0,
        pressure=101325.0,
        velocities=[0.0] * dimension,
        rotation=20.0,
        fraction=1.0,
        beta=1.0,
        face_edits={},
        workers=1,
        adaptive=False,
        amr={},
    )
    if result["preset"] in preset_names():
        result.update(preset_defaults(result["preset"]))
    return result


def preset_defaults(name):
    """Mesh and physics a catalog preset proposes for the setup form."""
    if name in TEMPLATES:
        return dict(reactive=False, t_end=1e-4)
    preset = get_preset(name)
    return dict(
        counts=list(preset["cells"]),
        lengths=list(preset["lengths"]),
        origins=[0.0] * preset["dimension"],
        t_end=preset["t_end"],
        cfl=preset["cfl"],
        limiter=preset["limiter"],
        gamma=preset["gamma"],
        reactive=preset["reactive"],
        mixture=preset.get("mixture", "h2_o2"),
    )


def _grid(spec):
    return dict(
        dimension=spec["dimension"],
        geometry=spec["geometry"],
        counts_xyz=list(spec["counts"]),
        lengths_xyz=list(spec["lengths"]),
        origins_xyz=list(spec["origins"]),
    )


def face_defaults(spec):
    """Preset and geometry face conditions plus the user's edits."""
    grid = _grid(spec)
    base = None
    if spec["geometry"] == "cartesian" and spec["preset"] in preset_names():
        base = dict(get_preset(spec["preset"])["boundaries"])
    result = normalize_faces(grid, base, _base=True)
    edits = spec.get("face_edits", {})
    for i, name in enumerate(face_keys(spec["dimension"])):
        if name in edits:
            result[i] = dict(edits[name])
    return result


def case_from_spec(spec):
    """Translate desktop inputs into a portable TORCH case."""
    dim = spec["dimension"]
    if spec["preset"] not in presets(dim, spec["geometry"]):
        raise ValueError("Initial condition does not match the grid")
    counts = list(spec["counts"])
    if len(counts) != dim or any(
        not isinstance(n, int) or n < 2 for n in counts
    ):
        raise ValueError("Enter at least two integer cells per active axis")
    case = dict(
        format="TORCH case",
        version=1,
        cells=counts,
        lengths=list(spec["lengths"]),
        origins=list(spec["origins"]),
        geometry=spec["geometry"],
        boundaries=dict(zip(face_keys(dim), face_defaults(spec))),
        t_end=spec["t_end"],
        cfl=spec["cfl"],
        gamma=spec["gamma"],
        limiter=spec["limiter"],
        flux=spec.get("flux", "hllc"),
        reactive=spec["reactive"],
        kinetic_model=spec["kinetic_model"],
        workers=spec.get("workers", 1),
    )
    if spec["reactive"]:
        if spec["fraction"] != 1:  # a preset may hold burned gas
            case["lambda"] = spec["fraction"]
        if spec["mixture"] in mixture_names():
            case["mixture"] = spec["mixture"]
        if spec["chemistry"]:
            case["chemistry"] = dict(spec["chemistry"])
        if spec["kinetic_model"] == "znd":
            case["beta"] = spec["beta"]
    if spec["preset"] in TEMPLATES:
        if len(spec["velocities"]) != dim:
            raise ValueError("Enter one local velocity per active axis")
        case["template"] = dict(
            name=spec["preset"],
            density=spec["density"],
            pressure=spec["pressure"],
            velocities=list(spec["velocities"]),
            rotation=spec["rotation"],
        )
    else:
        case["preset"] = spec["preset"]
    if spec.get("adaptive", False):
        case["adaptive"] = dict(spec.get("amr", {}))
    return case


def create_session(spec):
    """Create the session a desktop specification describes."""
    return build_session(case_from_spec(spec))


def new_prefix(folder):
    """Use a fresh collection for every new run or checkpoint branch."""
    if not str(folder).strip():
        raise ValueError("Choose a results folder")
    folder = Path(folder).expanduser()
    return folder / ("run_" + uuid.uuid4().hex[:12]) / "history"


def history_frames(prefix):
    data = json.loads(Path(str(prefix) + ".series.json").read_text())
    if data.get("schema_version") != 1 or "xdmf" not in data["formats"]:
        raise ValueError("Playback requires a series with HDF5/XDMF frames")
    frames = data["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("This series contains no frames")
    parent = Path(prefix).parent.resolve()
    previous_time = -1.0
    previous_step = -1
    for frame in frames:
        stem = frame["stem"]
        if Path(stem).name != stem:
            raise ValueError("Invalid series frame path")
        path = parent / (stem + ".h5")
        if not path.is_file():
            raise ValueError("A series frame is missing")
        if not np.isfinite(frame["time"]) or not isinstance(
            frame["step"], int
        ):
            raise ValueError("Invalid frame counters")
        if frame["time"] <= previous_time or frame["step"] <= previous_step:
            raise ValueError("Series frames are not ordered")
        previous_time, previous_step = frame["time"], frame["step"]
    return data


def config_spec(session):
    """Show saved mesh and physics without rebuilding initial data."""
    c = session.config
    dim = c["dimension"]
    result = defaults(dim, c.get("geometry", "cartesian"))
    gas = c.get("chemistry", {})
    known = gas.get("mixture", "h2_o2") in mixture_names()
    chemistry = {
        k: v
        for k, v in gas.items()
        if k != "mixture" and (not known or k == "reaction_cfl" and v > 0)
    }
    result.update(
        dimension=dim,
        counts=c["counts_xyz"],
        lengths=c["lengths_xyz"],
        origins=c.get("origins_xyz", [0.0] * dim),
        t_end=c["t_end"],
        cfl=c["cfl"],
        gamma=c["gamma"],
        limiter=c["limiter"],
        reactive=c["reactive"],
        kinetic_model=c["kinetic_model"],
        mixture=gas.get("mixture", "h2_o2") if known else "custom",
        chemistry=chemistry,
        flux=c["flux"],
        preset="uniform",
        workers=session.workers,
        adaptive=hasattr(session, "mesh"),
        amr=c.get("amr", {}),
    )
    result["face_edits"] = dict(zip(face_keys(dim), c["face_boundaries"]))
    result["coordinates"] = coordinates(c)
    return result

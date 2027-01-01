"""Shared benchmark presets and geometry templates.

Benchmark presets are read from ``presets.json`` in this package. Every
TORCH implementation ships an identical copy of ``spec/presets.json``,
so every language starts from the same initial conditions.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .torchBoundaries import azimuthal_axis

CATALOG = Path(__file__).with_name("presets.json")
TEMPLATES = ("uniform", "radial_blast", "rotating_equilibrium")


@lru_cache(maxsize=1)
def catalog():
    """Return the parsed preset catalog."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    if data.get("format") != "TORCH presets" or data.get("version") != 1:
        raise ValueError("Unsupported preset catalog")
    return data


def preset_names(dimension=None):
    """Benchmark preset identifiers, optionally for one dimension."""
    return tuple(
        p["id"]
        for p in catalog()["presets"]
        if dimension is None or p["dimension"] == dimension
    )


def get_preset(name):
    """Return one preset definition as a dict."""
    for preset in catalog()["presets"]:
        if preset["id"] == name:
            return preset
    raise KeyError(
        f"Unknown preset {name!r}; choose one of {preset_names()}"
    )


def cell_centers(counts, lengths, origins=None):
    """Logical cell-center coordinates, one array per x,y,z axis, each
    broadcast to the reversed (z,y,x) state shape.
    """
    dim = len(counts)
    origins = [0.0] * dim if origins is None else origins
    axes = [
        origins[k] + (np.arange(counts[k]) + 0.5) * lengths[k] / counts[k]
        for k in range(dim)
    ]
    grids = np.meshgrid(*axes[::-1], indexing="ij")
    return grids[::-1]


def _inside(region, coords):
    shape = region["shape"]
    if shape == "halfspace":
        return coords[region["axis"]] <= region["below"]
    if shape == "sphere":
        distance = sum(
            (x - c) ** 2 for x, c in zip(coords, region["center"])
        )
        return distance <= region["radius"] ** 2
    if shape == "box":
        mask = np.ones(coords[0].shape, dtype=bool)
        for x, low, high in zip(coords, region["min"], region["max"]):
            if low is not None:
                mask &= x >= low
            if high is not None:
                mask &= x < high
        return mask
    raise ValueError(f"Unknown preset region shape {shape!r}")


def preset_primitive(name, counts=None, lengths=None, origins=None):
    """Primitive initial state ``(dimension+2, *reversed counts)``."""
    return preset_state(name, counts, lengths, origins)[0]


def preset_state(name, counts=None, lengths=None, origins=None):
    """Primitive initial state and reactant mass fraction."""
    preset = get_preset(name)
    dim = preset["dimension"]
    counts = list(preset["cells"] if counts is None else counts)
    lengths = list(preset["lengths"] if lengths is None else lengths)
    if len(counts) != dim or len(lengths) != dim:
        raise ValueError(f"Preset {name!r} is {dim}D")
    coords = cell_centers(counts, lengths, origins)
    shape = coords[0].shape
    p = np.empty((dim + 2, *shape))
    background = preset["background"]
    p[0] = background["density"]
    p[1:-1] = np.asarray(background["velocity"], dtype=float).reshape(
        (dim,) + (1,) * dim
    )
    p[-1] = background["pressure"]
    fraction = np.full(shape, background.get("reactant", 1.0))
    for region in preset["regions"]:
        mask = _inside(region, coords)
        state = region["state"]
        if "density" in state:
            p[0][mask] = state["density"]
        if "velocity" in state:
            for k, value in enumerate(state["velocity"], 1):
                p[k][mask] = value
        if "pressure" in state:
            p[-1][mask] = state["pressure"]
        if "reactant" in state:
            fraction[mask] = state["reactant"]
    return p, fraction


def preset_options(name):
    """Session keyword options stored with a preset."""
    preset = get_preset(name)
    return dict(
        t_end=preset["t_end"],
        cfl=preset["cfl"],
        limiter=preset["limiter"],
        gamma=preset["gamma"],
        reactive=preset["reactive"],
        mixture=preset.get("mixture"),
        boundaries=dict(preset["boundaries"]),
    )


def template_primitive(
    name,
    config,
    *,
    density=1.0,
    pressure=101325.0,
    velocities=None,
    rotation=20.0,
):
    """Template initial state for any geometry.

    ``config`` needs ``dimension``, ``geometry``, ``counts_xyz``,
    ``lengths_xyz`` and ``origins_xyz``.
    """
    if name not in TEMPLATES:
        raise ValueError(f"Unknown template {name!r}")
    dim = config["dimension"]
    counts = list(config["counts_xyz"])
    lengths = list(config["lengths_xyz"])
    origins = list(config.get("origins_xyz", [0.0] * dim))
    velocities = [0.0] * dim if velocities is None else list(velocities)
    if len(velocities) != dim:
        raise ValueError("Enter one local velocity per active axis")
    if not density > 0 or not pressure > 0:
        raise ValueError("Density and pressure must be positive")
    coords = cell_centers(counts, lengths, origins)
    p = np.empty((dim + 2, *coords[0].shape))
    p[0], p[-1] = density, pressure
    for k, value in enumerate(velocities, 1):
        p[k] = value
    radius = coords[0]
    if name == "radial_blast":
        p[-1] *= np.where(radius < origins[0] + 0.25 * lengths[0], 10.0, 1.0)
    elif name == "rotating_equilibrium":
        azimuth = azimuthal_axis(config)
        if azimuth is None:
            raise ValueError(
                "Rotating equilibrium requires an azimuthal coordinate"
            )
        speed = rotation * radius
        if config.get("geometry") == "spherical":
            speed = speed * np.sin(coords[1])
        p[1:-1] = 0.0
        p[azimuth + 1] = speed
        p[-1] += 0.5 * p[0] * speed**2
    return p

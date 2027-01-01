"""Resumable simulation sessions on uniform logical grids.

A session stores only the current conservative state, composition and
integrated conservation balances, and advances one complete step at a
time with the finite-volume kernel (MUSCL reconstruction,
HLLC or Rusanov fluxes, SSPRK2 and Strang-split chemistry).
"""

import copy
import uuid
import warnings
from functools import cached_property

import numpy as np

from .torchChemistry import (
    LEGACY,
    make_chemistry,
    mixture_gamma,
    validate_chemistry,
)
from .torchPhysics import (
    FLUXES,
    KINETIC_MODELS,
    LIMITERS,
    conservative,
    physical_state,
    primitive,
    react,
    reaction_step,
)

DEFAULT_MAX_STEPS = 100000
CONFIG_KEYS = (
    "dimension",
    "counts_xyz",
    "lengths_xyz",
    "origins_xyz",
    "geometry",
    "face_boundaries",
    "t_end",
    "cfl",
    "gamma",
    "limiter",
    "flux",
    "reactive",
    "kinetic_model",
    "max_steps",
)
LEGACY_AXIS_TYPES = {
    "Open": "outflow",
    "Reflective": "wall",
    "Periodic": "periodic",
    "Inflow": "inflow",
}


def upgrade_config(config, adaptive=False):
    """Convert a v1.x/v2.x configuration to the v3 schema.

    Older Cartesian sessions without face conditions used the removed
    Hancock-HLLC kernel; they continue with HLLC. Older metric, face and
    adaptive sessions used Rusanov and keep it, so their continuation
    reproduces the original spatial discretization.
    """
    c = copy.deepcopy(config)
    dim = c["dimension"]
    if "flux" not in c:
        metric = (
            adaptive
            or c.get("geometry", "cartesian") != "cartesian"
            or "face_boundaries" in c
        )
        c["flux"] = "rusanov" if metric else "hllc"
    if "face_boundaries" not in c and "boundaries_xyz" in c:
        faces = []
        for name in c["boundaries_xyz"]:
            kind = LEGACY_AXIS_TYPES.get(name, name)
            low = dict(type=kind)
            if kind == "inflow":
                low["primitive"] = list(
                    c.get("inlet_primitive", [1.0, 0.0, 100.0, 101325.0])
                )
            high = dict(type="outflow") if kind == "inflow" else dict(low)
            faces.extend([low, high])
        c["face_boundaries"] = faces
    c.setdefault("geometry", "cartesian")
    c.setdefault("origins_xyz", [0.0] * dim)
    for key in (
        "boundaries_xyz",
        "inlet_primitive",
        "controller",
        "variant",
        "wavespeed",
    ):
        c.pop(key, None)
    if c["reactive"] and "chemistry" not in c:
        warnings.warn(
            "This file predates v3.0. It keeps its original chemistry, "
            "whose heat release is about ten times too high",
            stacklevel=3,
        )
        c["chemistry"] = dict(LEGACY)
    return c


def validate_counts(lengths, counts, cfl, t_end):
    for length, n in zip(lengths, counts):
        if (
            not isinstance(n, (int, np.integer))
            or isinstance(n, bool)
            or n < 2
        ):
            raise ValueError("Each active axis needs at least two cells")
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Lengths must be finite and positive")
    if not np.isfinite(cfl) or not 0 < cfl <= 0.5:
        raise ValueError("CFL must lie in (0, 0.5]")
    if not np.isfinite(t_end) or t_end < 0:
        raise ValueError("End time must be finite and nonnegative")


class Simulation:
    """Cartesian or orthogonal-metric simulation, resumable between
    steps.

    ``primitive`` has shape ``(dimension+2, nz, ny, nx)`` (only active
    axes are present) with components ``[rho, u_1..u_d, p]`` in
    the local coordinate basis. ``lengths`` and ``origins`` are in x,y,z
    order. ``boundaries`` follows
    :func:`torchBoundaries.normalize_faces`. Reactive gases take a
    catalog ``mixture`` (hydrogen-oxygen by default) and a ``chemistry``
    dict of parameters that replace its values.
    """

    def __init__(
        self,
        primitive,
        lengths,
        *,
        t_end,
        cfl=0.4,
        gamma=1.4,
        boundaries=None,
        limiter="VanLeer",
        flux="hllc",
        reactive=False,
        kinetic_model="arrhenius",
        mixture=None,
        chemistry=None,
        lambda_init=None,
        beta_init=None,
        max_steps=DEFAULT_MAX_STEPS,
        geometry="cartesian",
        origins=None,
        workers=1,
    ):
        from .torchBoundaries import normalize_faces

        primitive = np.array(primitive, dtype=float, copy=True)
        dim = primitive.ndim - 1
        if dim not in (1, 2, 3) or primitive.shape[0] != dim + 2:
            raise ValueError(
                "Primitives need shape (dimension+2, reversed spatial axes)"
            )
        lengths = [float(v) for v in np.atleast_1d(lengths)]
        if len(lengths) != dim:
            raise ValueError("Give one length per active axis in x,y,z order")
        self.config = dict(
            dimension=dim,
            counts_xyz=[int(n) for n in primitive.shape[1:][::-1]],
            lengths_xyz=lengths,
            origins_xyz=(
                [float(v) for v in np.atleast_1d(origins)]
                if origins is not None
                else [0.0] * dim
            ),
            geometry=geometry,
            t_end=float(t_end),
            cfl=float(cfl),
            gamma=float(gamma),
            limiter=limiter,
            flux=flux,
            reactive=bool(reactive),
            kinetic_model=kinetic_model,
            max_steps=max_steps,
        )
        if reactive:
            self.config["chemistry"] = make_chemistry(mixture, chemistry)
        elif mixture is not None or chemistry:
            raise ValueError("A mixture requires reactive chemistry")
        from .torchGeometry import validate_geometry

        validate_geometry(self.config)
        self.config["face_boundaries"] = normalize_faces(
            self.config, boundaries
        )
        self._validate_config()
        if not np.isfinite(primitive).all() or np.any(primitive[[0, -1]] <= 0):
            raise ValueError(
                "Initial density and pressure must be positive and finite"
            )
        if not reactive and (lambda_init is not None or beta_init is not None):
            raise ValueError("Composition requires reactive chemistry")
        if beta_init is not None and kinetic_model != "znd":
            raise ValueError("An induction fraction requires ZND kinetics")
        self.lam = self._fraction(lambda_init, "lambda") if reactive else None
        self.beta = (
            self._fraction(beta_init, "beta")
            if reactive and kinetic_model == "znd"
            else None
        )
        self.state = conservative(primitive, self.gamma)
        if not physical_state(self.state):
            raise ValueError("Nonphysical initial conservative state")
        self.time, self.steps = 0.0, 0
        self.run_id = str(uuid.uuid4())
        self.initial_integral = self.integral.copy()
        self.boundary_integral = np.zeros(dim + 2)
        self.source_integral = np.zeros(dim + 2)
        self.set_workers(workers)

    # -- execution ---------------------------------------------------

    @property
    def workers(self):
        return self.execution.workers

    @property
    def execution(self):
        if not hasattr(self, "_execution"):
            from .torchExecution import Execution

            self._execution = Execution()
        return self._execution

    def set_workers(self, workers):
        """Use ``workers`` (1-64) CPU threads for face fluxes."""
        from .torchExecution import Execution, validate_workers

        validate_workers(workers)
        if hasattr(self, "_execution"):
            self._execution.close()
        self._execution = Execution(workers)
        return self

    def close(self):
        """Release worker threads."""
        if hasattr(self, "_execution"):
            self._execution.close()

    def to_adaptive(self, **options):
        """Return an adaptive copy of this session."""
        from .torchAdaptive import AdaptiveSimulation

        return AdaptiveSimulation.from_uniform(self, **options)

    # -- validation --------------------------------------------------

    def _validate_config(self):
        from .torchBoundaries import normalize_faces
        from .torchGeometry import validate_geometry

        c = self.config
        dim = c.get("dimension")
        if (
            not isinstance(dim, (int, np.integer))
            or isinstance(dim, bool)
            or dim not in (1, 2, 3)
        ):
            raise ValueError("Invalid dimension")
        unknown = set(c) - set(CONFIG_KEYS) - {"amr", "chemistry"}
        if unknown:
            raise ValueError(f"Unknown configuration keys {sorted(unknown)}")
        for key in ("counts_xyz", "lengths_xyz", "origins_xyz"):
            if len(c[key]) != dim:
                raise ValueError("Incomplete mesh metadata")
        validate_counts(
            c["lengths_xyz"], c["counts_xyz"], c["cfl"], c["t_end"]
        )
        validate_geometry(c)
        if bool(c["reactive"]) != ("chemistry" in c):
            raise ValueError("Exactly the reactive runs need a chemistry")
        if c["reactive"]:
            c["chemistry"] = validate_chemistry(c["chemistry"])
        c["face_boundaries"] = normalize_faces(c, c["face_boundaries"])
        if not np.isfinite(c["gamma"]) or c["gamma"] <= 1:
            raise ValueError("gamma must be finite and greater than one")
        if c["limiter"] not in LIMITERS:
            raise ValueError(f"Unknown limiter; choose one of {LIMITERS}")
        if c["flux"] not in FLUXES:
            raise ValueError(f"Unknown flux; choose one of {FLUXES}")
        if c["kinetic_model"] not in KINETIC_MODELS:
            raise ValueError(
                f"Unknown kinetic model; choose one of {KINETIC_MODELS}"
            )
        if (
            not isinstance(c["max_steps"], (int, np.integer))
            or isinstance(c["max_steps"], bool)
            or c["max_steps"] < 1
        ):
            raise ValueError("Invalid maximum steps")

    def _fraction(self, values, name):
        shape = tuple(self.config["counts_xyz"][::-1])
        result = (
            np.ones(shape)
            if values is None
            else np.array(
                np.broadcast_to(np.asarray(values, dtype=float), shape)
                if np.ndim(values) == 0
                else values,
                dtype=float,
                copy=True,
            )
        )
        if (
            result.shape != shape
            or not np.isfinite(result).all()
            or np.any((result < 0) | (result > 1))
        ):
            raise ValueError(
                f"{name} must have the spatial shape and values in [0,1]"
            )
        return result

    # -- derived quantities ------------------------------------------

    @property
    def gamma(self):
        """Heat-capacity ratio: scalar if inert, else per cell."""
        return (
            mixture_gamma(self.lam, self.config["chemistry"])
            if self.config["reactive"]
            else self.config["gamma"]
        )

    @property
    def spacing(self):
        return np.array(self.config["lengths_xyz"]) / self.config["counts_xyz"]

    @cached_property
    def metrics(self):
        from .torchGeometry import Metrics

        return Metrics(self.config)

    @property
    def volumes(self):
        """Cell volumes with the shape of one state component."""
        return self.metrics.volumes

    @property
    def fractions(self):
        """Transported fractions: none, lambda, or lambda and beta."""
        return [q for q in (self.lam, self.beta) if q is not None]

    @fractions.setter
    def fractions(self, values):
        self.lam, self.beta = (*values, None, None)[:2]

    @property
    def integral(self):
        """Volume integrals of every conservative component."""
        weighted = self.state * self.volumes
        return weighted.reshape(len(self.state), -1).sum(axis=1)

    @property
    def primitive(self):
        return primitive(self.state, self.gamma)

    @property
    def balance_residual(self):
        """Integral change plus outward flux minus sources; zero up to
        roundoff for a conservative step sequence.
        """
        return (
            self.integral
            - self.initial_integral
            + self.boundary_integral
            - self.source_integral
        )

    @property
    def completed(self):
        return self.time == self.config["t_end"]

    # -- stepping ----------------------------------------------------

    def _stable_dt(self, state, fractions):
        from .torchFiniteVolume import cfl_dt

        lam = fractions[0] if fractions else None
        return cfl_dt(state, lam, self.config, self.metrics)

    def _advance(self, state, fractions, dt):
        from .torchFiniteVolume import advance

        return advance(
            state, fractions, dt, self.config, self.metrics, self.execution
        )

    def _react(self, state, fractions, dt):
        lam, beta = (*fractions, None)[:2]
        state, lam, beta = react(
            state,
            lam,
            beta,
            dt,
            self.config["chemistry"],
            self.config["kinetic_model"],
        )
        return state, [lam] if beta is None else [lam, beta]

    def _commit(self, state, fractions):
        self.state, self.fractions = state, fractions

    def step(self):
        """Advance one Strang-split step; a failed step leaves the
        session unchanged.
        """
        if self.completed:
            return
        c = self.config
        if self.steps >= c["max_steps"]:
            raise RuntimeError(
                "Maximum steps reached before requested final time"
            )
        start, initial = self.state, self.fractions
        dt = min(self._stable_dt(start, initial), c["t_end"] - self.time)
        if c["reactive"]:
            lam, beta = (*initial, None)[:2]
            dt = min(dt, reaction_step(start, lam, beta, c["chemistry"]))
        for _ in range(60):
            if not np.isfinite(dt) or dt <= 0 or self.time + dt == self.time:
                raise RuntimeError(
                    "Integration stalled before requested final time"
                )
            old, fractions = start, initial
            if c["reactive"]:
                old, fractions = self._react(start, initial, dt / 2)
                allowed = self._stable_dt(old, fractions)
                if dt > allowed * (1 + 1e-12):
                    dt = min(dt / 2, allowed)
                    continue
            try:
                state, fractions, boundary, source = self._advance(
                    old, fractions, dt
                )
            except RuntimeError:
                dt /= 2
                continue
            if c["reactive"]:
                hydro = state
                state, fractions = self._react(hydro, fractions, dt / 2)
                released = (old[-1] - start[-1]) + (state[-1] - hydro[-1])
                source[-1] += np.sum(released * self.volumes)
                if not physical_state(state):
                    raise RuntimeError("Reaction produced a nonphysical state")
            self._commit(state, fractions)
            self.boundary_integral += boundary
            self.source_integral += source
            self.time = min(self.time + dt, c["t_end"])
            self.steps += 1
            return
        raise RuntimeError("Could not find a positive, stable step")

    def run(
        self,
        *,
        step_limit=None,
        checkpoint=None,
        checkpoint_every=0,
        output_prefix=None,
        output_every=1,
        formats=("vtk", "xdmf"),
        callback=None,
    ):
        """Run to the configured end time, or pause after ``step_limit``
        additional steps.

        Periodic outputs and checkpoints never shorten a numerical step,
        so a restart reproduces the uninterrupted step sequence.
        ``callback(session)`` runs after every completed step.
        """
        for value in (step_limit, checkpoint_every, output_every):
            if value is not None and (
                not isinstance(value, (int, np.integer))
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError("Step intervals must be nonnegative integers")
        if checkpoint_every and not checkpoint:
            raise ValueError(
                "checkpoint_every requires a checkpoint destination"
            )
        if output_prefix and output_every < 1:
            raise ValueError("output_every must be positive")
        from .torchIO import TemporalWriter, write_checkpoint

        writer = (
            TemporalWriter(output_prefix, self, formats)
            if output_prefix
            else None
        )
        if writer:
            writer.append(self)
        count = 0
        while not self.completed and (
            step_limit is None or count < step_limit
        ):
            self.step()
            count += 1
            if (
                checkpoint
                and checkpoint_every
                and self.steps % checkpoint_every == 0
            ):
                write_checkpoint(checkpoint, self)
            if writer and self.steps % output_every == 0:
                writer.append(self)
            if callback is not None:
                callback(self)
        if checkpoint:
            write_checkpoint(checkpoint, self)
        if writer:
            writer.append(self)
        return self

    # -- persistence -------------------------------------------------

    def save(self, path):
        """Write a restart checkpoint."""
        from .torchIO import write_checkpoint

        write_checkpoint(path, self)

    @classmethod
    def load(cls, path, *, t_end=None):
        """Read a checkpoint, optionally extending its end time."""
        from .torchIO import read_checkpoint

        result = read_checkpoint(path)
        if t_end is not None:
            if not np.isfinite(t_end) or t_end < result.time:
                raise ValueError(
                    "New end time must be finite and not precede checkpoint"
                )
            result.config["t_end"] = float(t_end)
        return result

    @classmethod
    def preset(cls, name, counts=None, *, lengths=None, **options):
        """Create a session from a catalog preset, x,y,z counts."""
        from .torchPresets import preset_options, preset_state

        p, fraction = preset_state(
            name, counts, lengths, options.get("origins")
        )
        defaults = preset_options(name)
        if "boundaries" in options and isinstance(
            options["boundaries"], dict
        ):
            defaults["boundaries"].update(options.pop("boundaries"))
        defaults.update(options)
        if not defaults["reactive"] and "mixture" not in options:
            defaults["mixture"] = None
        if defaults["reactive"] and defaults.get("lambda_init") is None:
            defaults["lambda_init"] = fraction
        from .torchPresets import get_preset

        lengths = (
            get_preset(name)["lengths"] if lengths is None else lengths
        )
        return cls(p, lengths, **defaults)

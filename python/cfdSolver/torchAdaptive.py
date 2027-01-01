"""Conservative 1D/2D/3D dyadic AMR with a shared-face SSPRK2 update."""

import copy

import numpy as np

from .torchAdaptiveGeometry import (
    LeafMesh,
    canonical_order,
    children,
    settings,
    volume,
)
from .torchBoundaries import ghost, normalize_faces
from .torchFiniteVolume import BLOCK_CELLS, _gamma, ssprk2
from .torchFlux import flux_function
from .torchGeometry import metric_source
from .torchPhysics import conservative, kinetic_energy, primitive
from .torchSession import Simulation


def face_values(mesh, state, fractions, config, reconstruct=True):
    """Primitive states, gammas and fractions on both face sides."""
    gamma = _gamma(fractions, config)
    varying = config["reactive"]
    p = primitive(state, gamma)
    left, right = p[:, mesh.left], p[:, mesh.right]
    gl, gr = gamma, gamma
    if varying:
        gl, gr = gamma[mesh.left], gamma[mesh.right]
    ql = [q[mesh.left] for q in fractions]
    qr = [q[mesh.right] for q in fractions]
    walls = []
    for k, r in enumerate(mesh.ranges):
        for side in (-1, 1):
            ids = r.start + np.flatnonzero(mesh.sides[r] == side)
            if not len(ids):
                continue
            face = config["face_boundaries"][2 * k + (side == 1)]
            outer, inner = (left, right) if side == -1 else (right, left)
            go, gi = (gl, gr) if side == -1 else (gr, gl)
            qo, qi = (ql, qr) if side == -1 else (qr, ql)
            pp, gg, qs = ghost(
                inner[:, ids],
                gi[ids] if varying else gi,
                [q[ids] for q in qi],
                face,
                k,
                side,
                config.get("chemistry"),
            )
            outer[:, ids] = pp
            if varying:
                go[ids] = gg
            for target, q in zip(qo, qs):
                target[ids] = q
            if face["type"] == "wall":
                walls.append((k, ids, outer, inner))
    if reconstruct and config["amr"]["order"] == 2:
        _, change_l, change_r = mesh.gradients(p, left, right)
        left += change_l
        right += change_r
        # A wall reflects the reconstructed interior state, so mass,
        # energy and species fluxes vanish exactly, also on fine wall
        # faces.
        for k, ids, outer, inner in walls:
            outer[:, ids] = inner[:, ids]
            outer[k + 1, ids] *= -1
    return left, right, gl, gr, ql, qr


def rhs(mesh, state, fractions, config, execution, first_order=False):
    """Rates on leaves; see :func:`torchFiniteVolume.rhs`."""
    left, right, gl, gr, ql, qr = face_values(
        mesh, state, fractions, config, not first_order
    )
    flux = np.empty_like(left)
    normal_flux = flux_function(config["flux"])
    varying = config["reactive"]

    def evaluate(task):
        k, r = task
        flux[:, r] = normal_flux(
            left[:, r],
            right[:, r],
            gl[r] if varying else gl,
            gr[r] if varying else gr,
            k,
        )

    tasks = (
        (k, slice(a, min(a + BLOCK_CELLS, r.stop)))
        for k, r in enumerate(mesh.ranges)
        for a in range(r.start, r.stop, BLOCK_CELLS)
    )
    for _ in execution.map(evaluate, tasks):
        pass
    carried = [
        flux[0] * mesh.face_areas * np.where(flux[0] >= 0, a, b)
        for a, b in zip(ql, qr)
    ]
    flux *= mesh.face_areas
    boundary = flux[:, mesh.sides == 1].sum(axis=1) - flux[
        :, mesh.sides == -1
    ].sum(axis=1)
    change = mesh.gather(np.add, -flux, flux) / mesh.volumes
    species = [mesh.gather(np.add, -q, q) / mesh.volumes for q in carried]
    integrated = np.zeros(len(state))
    source = metric_source(
        config,
        primitive(state, _gamma(fractions, config)),
        mesh.divergence,
    )
    if source is not None:
        change += source
        integrated = np.sum(source * mesh.volumes, axis=1)
    return change, species, boundary, integrated


def cfl(mesh, state, fractions, config):
    """Largest stable global step from reconstructed face speeds."""
    left, right, gl, gr, _, _ = face_values(mesh, state, fractions, config)
    normal = mesh.directions + 1
    faces = np.arange(len(normal))
    speed = np.maximum(
        abs(left[normal, faces]) + np.sqrt(gl * left[-1] / left[0]),
        abs(right[normal, faces]) + np.sqrt(gr * right[-1] / right[0]),
    )
    rate = mesh.gather(np.add, speed * mesh.face_areas)
    return config["cfl"] / np.max(0.5 * rate / mesh.volumes)


def _coarsening_groups(mesh, eligible, tag):
    """Complete sibling sets whose removal keeps the 2:1 balance.

    Returns a group number per leaf (-1 for leaves that stay) and the
    parent keys.
    """
    d = mesh.dimension
    group = np.full(len(tag), -1)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return group, np.empty((0, d + 1), np.int64)
    parents = mesh.keys[ids] // 2
    parents[:, 0] = mesh.levels[ids] - 1
    _, first, inverse, count = np.unique(
        mesh._encode(parents[:, 0], parents[:, 1:]),
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    group[ids] = inverse.ravel()
    accepted = count == 2**d
    i, j = mesh.left[mesh.interior], mesh.right[mesh.interior]
    for a, b in ((i, j), (j, i)):
        blocked = (
            (group[a] >= 0)
            & (group[a] != group[b])
            & (mesh.levels[b] + tag[b] > mesh.levels[a])
        )
        accepted[group[a[blocked]]] = False
    number = np.append(np.where(accepted, np.cumsum(accepted) - 1, -1), -1)
    return number[group], parents[first][accepted]


def _prolong(mesh, state, gradient, ids, config):
    """Conservative linear child states of the leaves ``ids``."""
    keys = children(mesh.keys[ids])
    n, siblings, _ = keys.shape
    width = mesh.widths[ids, None] / 2
    low = mesh.origin + keys[:, :, 1:] * (
        np.array(config["lengths_xyz"])
        / np.array(config["counts_xyz"])
        / 2.0 ** keys[:, :, :1]
    )
    values = np.repeat(state[:, ids, None], siblings, axis=2)
    if gradient is not None:
        d = mesh.dimension
        weights = volume(
            config, low.reshape(-1, d), (low + width).reshape(-1, d)
        ).reshape(n, siblings)
        offset = low + 0.5 * width - mesh.centers[ids, None]
        change = np.einsum("ncd,dvn->vnc", offset, gradient[:, :, ids])
        # Correct the volume-weighted mean on curved cells.
        change -= (
            np.sum(change * weights, axis=2) / np.sum(weights, axis=1)
        )[:, :, None]
        trial = values + change
        physical = np.all(
            (trial[0] > 1e-12)
            & (trial[-1] - kinetic_energy(trial) > 1e-12),
            axis=1,
        )
        values = np.where(physical[:, None], trial, values)
    return keys.reshape(n * siblings, -1), values.reshape(len(state), -1)


def remesh(mesh, state, fractions, config, refine=None, coarsen=True):
    """Coarsen and refine with 2:1 balance in one transaction."""
    options, levels = config["amr"], mesh.levels
    left, right, gl, gr, _, _ = face_values(
        mesh, state, fractions, config, False
    )
    a, b = left[[0, -1]], right[[0, -1]]
    jumps = np.max(abs(a - b) / np.maximum(abs(a) + abs(b), 1e-14), axis=0)
    indicator = mesh.gather(np.maximum, jumps)
    tag = (
        indicator > options["refine_threshold"]
        if refine is None
        else np.asarray(refine, dtype=bool)
    )
    if tag.shape != indicator.shape:
        raise ValueError("Refinement mask must match leaves")
    tag = (tag | (levels < options["min_level"])) & (
        levels < options["max_level"]
    )
    i, j = mesh.left[mesh.interior], mesh.right[mesh.interior]
    for _ in range(options["max_level"] + 1):
        new = levels + tag
        low = np.concatenate((j[new[i] > new[j] + 1], i[new[j] > new[i] + 1]))
        if not len(low):
            break
        tag[low] = True
    eligible = (
        coarsen
        & (levels > options["min_level"])
        & ~tag
        & (indicator < options["coarsen_threshold"])
    )
    group, parents = _coarsening_groups(mesh, eligible, tag)
    growth = 2**mesh.dimension - 1
    count = len(tag) + (int(tag.sum()) - len(parents)) * growth
    budget_limited = bool(count > options["max_cells"])
    if budget_limited:
        # Coarsening stays valid when refinements are deferred; capacity
        # never causes a partial or unbalanced mesh transaction.
        tag[:] = False
    refined = np.flatnonzero(tag)
    if not len(refined) and not len(parents):
        return mesh, state, fractions, budget_limited, False

    kept = np.flatnonzero(~tag & (group < 0))
    keys = [mesh.keys[kept]]
    states = [state[:, kept]]
    species = [[q[kept]] for q in fractions]
    if len(parents):
        ids = np.flatnonzero(group >= 0)
        target, weights = group[ids], mesh.volumes[ids]

        def total(values):
            return np.bincount(target, values, minlength=len(parents))

        mass = total(state[0, ids] * weights)
        keys.append(parents)
        states.append(
            np.stack([total(row[ids] * weights) for row in state])
            / total(weights)
        )
        for group_q, q in zip(species, fractions):
            mean = total(state[0, ids] * q[ids] * weights) / mass
            group_q.append(np.clip(mean, 0, 1))
    if len(refined):
        gradient = None
        if options["order"] == 2:
            gradient = mesh.gradients(
                state, conservative(left, gl), conservative(right, gr)
            )[0]
        child_keys, values = _prolong(mesh, state, gradient, refined, config)
        keys.append(child_keys)
        states.append(values)
        for group_q, q in zip(species, fractions):
            group_q.append(np.repeat(q[refined], growth + 1))
    keys = np.concatenate(keys)
    order = canonical_order(keys)
    return (
        LeafMesh(config, keys),
        np.concatenate(states, axis=1)[:, order],
        [np.concatenate(q)[order] for q in species],
        budget_limited,
        True,
    )


class AdaptiveSimulation(Simulation):
    """Leaf simulation with fixed root counts in configuration metadata.
    """

    @classmethod
    def from_uniform(cls, session, **options):
        if isinstance(session, cls):
            raise ValueError("Session is already adaptive")
        result = cls.__new__(cls)
        result.config = copy.deepcopy(session.config)
        result.config["amr"] = settings(**options)
        result.config["face_boundaries"] = normalize_faces(
            result.config, result.config["face_boundaries"]
        )
        result._validate_config()
        result.mesh = LeafMesh(result.config)
        result.state = session.state.reshape(len(session.state), -1).copy()
        result.fractions = [q.ravel().copy() for q in session.fractions]
        for key in ("time", "steps", "run_id"):
            setattr(result, key, getattr(session, key))
        for key in (
            "initial_integral",
            "boundary_integral",
            "source_integral",
        ):
            setattr(result, key, getattr(session, key).copy())
        result.regrids, result.mesh_revision = 0, 0
        result.budget_limited = False
        result.set_workers(session.workers)
        for _ in range(result.config["amr"]["max_level"]):
            result.regrid()
        return result

    @property
    def volumes(self):
        return self.mesh.volumes

    def _fraction(self, values, name):
        q = np.asarray(values, dtype=float)
        if (
            q.shape != (len(self.mesh.keys),)
            or not np.isfinite(q).all()
            or np.any((q < 0) | (q > 1))
        ):
            raise ValueError(f"Invalid adaptive {name}")
        return q.copy()

    def regrid(self, refine=None, coarsen=True):
        """Adapt the mesh now, by indicator or an explicit leaf mask."""
        self._replace(
            remesh(
                self.mesh,
                self.state,
                self.fractions,
                self.config,
                refine,
                coarsen,
            )
        )

    def _replace(self, result):
        self.mesh, self.state, self.fractions, budget, changed = result
        self.budget_limited = budget
        self.regrids += 1
        self.mesh_revision += int(changed)

    def _stable_dt(self, state, fractions):
        return cfl(self.mesh, state, fractions, self.config)

    def _advance(self, state, fractions, dt):
        return ssprk2(
            lambda u, q, first: rhs(
                self.mesh, u, q, self.config, self.execution, first
            ),
            state,
            fractions,
            dt,
        )

    def _commit(self, state, fractions):
        if (self.steps + 1) % self.config["amr"]["regrid_every"]:
            super()._commit(state, fractions)
        else:
            self._replace(remesh(self.mesh, state, fractions, self.config))

"""Metric-aware MUSCL finite volumes with SSPRK2 and face boundaries.

Uniform grids of every dimension and geometry use this kernel. Primitive
reconstruction is second order on uniform logical grids, the normal flux
is HLLC or Rusanov and conservative species are transported first order.
A failed stage retries with constant reconstruction.

Each coordinate direction is swept in blocks of about ``BLOCK_CELLS``
cells. All work arrays of a block fit in the processor cache, and each
thread takes one block at a time. The block size never depends on the
number of workers, so neither do the results.
"""

import numpy as np

from .torchBoundaries import ghost
from .torchChemistry import mixture_gamma
from .torchExecution import Execution
from .torchFlux import flux_function
from .torchGeometry import Metrics
from .torchPhysics import (
    conservative,
    physical_state,
    primitive,
)

__all__ = ["advance", "cfl_dt", "conservative", "primitive", "rhs", "ssprk2"]

BLOCK_CELLS = 8192


def _gamma(fractions, c):
    if not c["reactive"]:
        return c["gamma"]
    return mixture_gamma(fractions[0], c["chemistry"])


def limited(a, b, name):
    """Limited slope from backward and forward differences."""
    if name in ("VanLeer", "Albada"):
        product = np.maximum(a * b, 0.0)
        total = a + b
        if name == "VanLeer":
            return 2 * product / (total + 1e-300)
        return product * total / (a * a + b * b + 1e-300)
    x, y = abs(a), abs(b)
    if name == "MINBEE":
        size = np.minimum(x, y)
    elif name == "Superbee":
        size = np.maximum(np.minimum(2 * x, y), np.minimum(x, 2 * y))
    else:
        size = np.minimum(
            2 * np.minimum(x, y),
            np.minimum((2 * y + x) / 3, (y + 2 * x) / 3),
        )
    return np.where(a * b > 0, np.copysign(size, b), 0.0)


def _blocks(shape, direction):
    """View shape ``(slower, n, faster)`` of a direction and its block
    slices over the transverse cells.
    """
    axis = len(shape) - 1 - direction
    n = shape[axis]
    slow = int(np.prod(shape[:axis], dtype=int))
    fast = int(np.prod(shape[axis + 1:], dtype=int))
    everything = slice(None)
    if slow > 1:
        size = max(1, BLOCK_CELLS // (n * fast))
        blocks = [
            (slice(a, a + size), everything, everything)
            for a in range(0, slow, size)
        ]
    else:
        size = max(1, BLOCK_CELLS // n)
        blocks = [
            (everything, everything, slice(a, a + size))
            for a in range(0, fast, size)
        ]
    return (slow, n, fast), blocks


def _pad(p, gamma, fractions, c, direction):
    """Add one boundary layer on both sides of the swept axis."""
    n = p.shape[2]
    pp = np.empty((p.shape[0], p.shape[1], n + 2, p.shape[3]))
    pp[:, :, 1:-1] = p
    varying = np.ndim(gamma) > 0
    gg = gamma
    if varying:
        gg = np.empty(pp.shape[1:])
        gg[:, 1:-1] = gamma
    qq = [np.empty(pp.shape[1:]) for _ in fractions]
    for padded, q in zip(qq, fractions):
        padded[:, 1:-1] = q
    for side, target in ((-1, 0), (1, -1)):
        face = c["face_boundaries"][2 * direction + (side == 1)]
        periodic = face["type"] == "periodic"
        index = -1 if (side == -1) == periodic else 0
        plane = p[:, :, index]
        g = gamma[:, index] if varying else gamma
        qs = [q[:, index] for q in fractions]
        if not periodic:
            plane, g, qs = ghost(
                plane, g, qs, face, direction, side, c.get("chemistry")
            )
        pp[:, :, target] = plane
        if varying:
            gg[:, target] = g
        for padded, q in zip(qq, qs):
            padded[:, target] = q
    return pp, gg, qq


def _sweep(p, gamma, fractions, area, volumes, c, direction, first_order):
    """Rates and outward boundary flux of one block of pencils."""
    faces = c["face_boundaries"][2 * direction: 2 * direction + 2]
    pp, gg, qq = _pad(p, gamma, fractions, c, direction)
    left, right = pp[:, :, :-1], pp[:, :, 1:]
    if first_order:
        left, right = left.copy(), right.copy()
    else:
        difference = right - left
        slope = np.zeros_like(pp)
        inner = slope[:, :, 1:-1]
        inner[...] = limited(
            difference[:, :, :-1], difference[:, :, 1:], c["limiter"]
        )
        inner *= 0.5
        valid = (p[0] - abs(inner[0]) > 1e-12) & (
            p[-1] - abs(inner[-1]) > 1e-12
        )
        if not valid.all():
            inner *= valid
        if faces[0]["type"] == "periodic":
            slope[:, :, 0], slope[:, :, -1] = slope[:, :, -2], slope[:, :, 1]
        left = left + slope[:, :, :-1]
        right = right - slope[:, :, 1:]
    varying = np.ndim(gg) > 0
    gl, gr = (gg[:, :-1].copy(), gg[:, 1:].copy()) if varying else (gg, gg)
    for face, index, a, b, ga, gb in (
        (faces[0], 0, left, right, gl, gr),
        (faces[1], -1, right, left, gr, gl),
    ):
        # A wall reflects the reconstructed interior state, so mass,
        # energy and species fluxes vanish exactly.
        if face["type"] == "wall":
            a[:, :, index] = b[:, :, index]
            a[direction + 1, :, index] *= -1
            if varying:
                ga[:, index] = gb[:, index]
    flux = flux_function(c["flux"])(left, right, gl, gr, direction)
    flux *= area
    rate = flux[:, :, :-1] - flux[:, :, 1:]
    rate /= volumes
    outward = (flux[:, :, -1] - flux[:, :, 0]).sum(axis=(1, 2))
    species = []
    for q in qq:
        carried = flux[0] * np.where(flux[0] >= 0, q[:, :-1], q[:, 1:])
        species.append((carried[:, :-1] - carried[:, 1:]) / volumes)
    return rate, species, outward


def _face_shape(shape):
    return shape[0], shape[1] + 1, shape[2]


def rhs(state, fractions, c, metrics, first_order=False, execution=None):
    """Rates of the conservative state and of ``rho*fraction``, the
    outward boundary flux and the volume-integrated geometric source.
    """
    dim = c["dimension"]
    execution = execution or Execution()
    gamma = _gamma(fractions, c)
    p = primitive(state, gamma)
    source = metrics.source(p)
    if source is None:
        change = np.zeros_like(state)
        integrated = np.zeros(dim + 2)
    else:
        integrated = (
            (source * metrics.volumes).reshape(dim + 2, -1).sum(axis=1)
        )
        change = source
    species = [np.zeros_like(q) for q in fractions]
    outward = np.zeros(dim + 2)
    for d in range(dim):
        shape, blocks = _blocks(state.shape[1:], d)
        pv = p.reshape(dim + 2, *shape)
        gv = gamma.reshape(shape) if c["reactive"] else gamma
        qv = [q.reshape(shape) for q in fractions]
        volumes = metrics.volumes.reshape(shape)
        area = metrics.areas[d].reshape(_face_shape(shape))
        change_view = change.reshape(dim + 2, *shape)
        species_view = [q.reshape(shape) for q in species]

        def evaluate(block):
            rate, carried, boundary = _sweep(
                pv[(slice(None), *block)],
                gv[block] if c["reactive"] else gv,
                [q[block] for q in qv],
                area[block],
                volumes[block],
                c,
                d,
                first_order,
            )
            # Blocks are disjoint, so workers may write concurrently.
            change_view[(slice(None), *block)] += rate
            for target, value in zip(species_view, carried):
                target[block] += value
            return boundary

        for boundary in execution.map(evaluate, blocks):
            outward += boundary
    return change, species, outward, integrated


def cfl_dt(state, lam, c, metrics=None):
    """Largest stable step from acoustic face speeds."""
    metrics = metrics or Metrics(c)
    dim = c["dimension"]
    gamma = _gamma([lam], c)
    p = primitive(state, gamma)
    sound = np.sqrt(gamma * p[-1] / p[0])
    rate = np.zeros(state.shape[1:])
    for d in range(dim):
        shape, _ = _blocks(state.shape[1:], d)
        pv = p.reshape(dim + 2, *shape)
        speed = np.empty((shape[0], shape[1] + 2, shape[2]))
        speed[:, 1:-1] = (abs(p[d + 1]) + sound).reshape(shape)
        for side, target, index in ((-1, 0, 0), (1, -1, -1)):
            face = c["face_boundaries"][2 * d + (side == 1)]
            if face["type"] == "periodic":
                speed[:, target] = speed[:, -2 if side == -1 else 1]
                continue
            g = gamma.reshape(shape)[:, index] if c["reactive"] else gamma
            pf, gf, _ = ghost(
                pv[:, :, index], g, [], face, d, side, c.get("chemistry")
            )
            speed[:, target] = abs(pf[d + 1]) + np.sqrt(gf * pf[-1] / pf[0])
        weighted = np.maximum(speed[:, :-1], speed[:, 1:])
        weighted *= metrics.areas[d].reshape(_face_shape(shape))
        rate += np.maximum(weighted[:, :-1], weighted[:, 1:]).reshape(
            rate.shape
        )
    return c["cfl"] / np.max(rate / metrics.volumes)


def _bounded(q):
    return np.isfinite(q).all() and q.min() >= -1e-12 and q.max() <= 1 + 1e-12


def ssprk2(rates, state, fractions, dt):
    """SSPRK2 step with a first-order fallback on lost positivity.

    ``rates(state, fractions, first_order)`` returns the same values as
    :func:`rhs`. Uniform and adaptive grids share this integrator.
    """
    conserved = [state[0] * q for q in fractions]
    for first_order in (False, True):
        k1, q1, b1, s1 = rates(state, fractions, first_order)
        k1 *= dt
        k1 += state
        stage = k1
        if not physical_state(stage):
            continue
        stage_q = [(q + dt * k) / stage[0] for q, k in zip(conserved, q1)]
        if not all(_bounded(q) for q in stage_q):
            continue
        stage_q = [np.clip(q, 0, 1) for q in stage_q]
        k2, q2, b2, s2 = rates(stage, stage_q, first_order)
        k2 *= dt
        k2 += stage
        k2 += state
        k2 *= 0.5
        result = k2
        if not physical_state(result):
            continue
        final_q = [
            0.5 * (q + stage[0] * f + dt * k) / result[0]
            for q, f, k in zip(conserved, stage_q, q2)
        ]
        if not all(_bounded(q) for q in final_q):
            continue
        return (
            result,
            [np.clip(q, 0, 1) for q in final_q],
            0.5 * dt * (b1 + b2),
            0.5 * dt * (s1 + s2),
        )
    raise RuntimeError("Finite-volume update lost positivity; reduce CFL")


def advance(state, fractions, dt, c, metrics=None, execution=None):
    """Advance the hydrodynamics of a uniform grid by ``dt``."""
    metrics = metrics or Metrics(c)
    return ssprk2(
        lambda u, q, first: rhs(u, q, c, metrics, first, execution),
        state,
        fractions,
        dt,
    )

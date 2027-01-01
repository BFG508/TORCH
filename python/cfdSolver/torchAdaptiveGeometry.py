"""Balanced dyadic leaf meshes and exact orthogonal box metrics."""

import numpy as np


DEFAULTS = dict(
    max_level=2,
    min_level=0,
    refine_threshold=0.08,
    coarsen_threshold=0.02,
    regrid_every=3,
    max_cells=100000,
    order=2,
)


def settings(**overrides):
    """Validated adaptivity settings with defaults filled in."""
    result = dict(DEFAULTS)
    if set(overrides) - set(result):
        raise ValueError("Unknown adaptivity option")
    result.update(overrides)
    for key in (
        "max_level",
        "min_level",
        "regrid_every",
        "max_cells",
        "order",
    ):
        value = result[key]
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ValueError("AMR counts and levels must be integers")
        result[key] = int(value)
    if not (
        0 <= result["min_level"] <= result["max_level"] <= 8
        and result["regrid_every"] >= 1
        and 2 <= result["max_cells"] <= 2_000_000
        and result["order"] in (1, 2)
    ):
        raise ValueError("Invalid AMR levels, interval, capacity or order")
    low, high = result["coarsen_threshold"], result["refine_threshold"]
    if not np.isfinite([low, high]).all() or not 0 <= low < high <= 1:
        raise ValueError("Require 0 <= coarsen threshold < refine <= 1")
    return result


def child_offsets(dimension):
    """Child index offsets of a refined leaf, first axis fastest."""
    return np.indices((2,) * dimension).reshape(dimension, -1)[::-1].T


def children(keys):
    """Keys of all children, shape ``(parents, 2**d, d+1)``."""
    keys = np.atleast_2d(np.asarray(keys, dtype=np.int64))
    offsets = child_offsets(keys.shape[1] - 1)
    result = np.empty((len(keys), len(offsets), keys.shape[1]), np.int64)
    result[:, :, 0] = keys[:, None, 0] + 1
    result[:, :, 1:] = 2 * keys[:, None, 1:] + offsets
    return result


def canonical_order(keys):
    """Leaf ordering: level, then z, y, x with x fastest."""
    return np.lexsort((*keys[:, 1:].T, keys[:, 0]))


def volume(c, low, high):
    d, g = c["dimension"], c.get("geometry", "cartesian")
    width = high - low
    if g == "cartesian":
        return np.prod(width, axis=1)
    shell2 = (high[:, 0] ** 2 - low[:, 0] ** 2) / 2
    if g == "spherical":
        shell3 = (high[:, 0] ** 3 - low[:, 0] ** 3) / 3
        if d == 1:
            return 4 * np.pi * shell3
        result = shell3 * (np.cos(low[:, 1]) - np.cos(high[:, 1]))
        return result * (width[:, 2] if d == 3 else 2 * np.pi)
    if d == 1:
        return 2 * np.pi * shell2
    if g == "cylindrical" and d == 2:
        return 2 * np.pi * shell2 * width[:, 1]
    return shell2 * np.prod(width[:, 1:], axis=1)


def area(c, direction, position, low, high):
    d, g = c["dimension"], c.get("geometry", "cartesian")
    width = high - low
    if g == "cartesian":
        return np.prod(np.delete(width, direction, axis=1), axis=1)
    r0, r1 = low[:, 0], high[:, 0]
    shell2 = (r1**2 - r0**2) / 2
    if d == 1:
        return (
            4 * np.pi * position**2
            if g == "spherical"
            else 2 * np.pi * position
        )
    if g == "spherical":
        azimuth = width[:, 2] if d == 3 else 2 * np.pi
        if direction == 0:
            return (
                position**2
                * (np.cos(low[:, 1]) - np.cos(high[:, 1]))
                * azimuth
            )
        if direction == 1:
            return shell2 * np.sin(position) * azimuth
        return shell2 * width[:, 1]
    if g == "cylindrical" and d == 2:
        return (
            2 * np.pi * position * width[:, 1]
            if direction == 0
            else 2 * np.pi * shell2
        )
    if direction == 0:
        return position * np.prod(width[:, 1:], axis=1)
    if direction == 1:
        return width[:, 0] * (width[:, 2] if d == 3 else 1)
    return shell2 * width[:, 1]


class LeafMesh:
    """A forest of binary, quad or octrees with one flux per subface.

    Faces are grouped by direction (``ranges[k]``). ``left``/``right``
    hold the adjacent leaves, or -1 outside the domain.
    """

    def __init__(self, config, keys=None):
        self.config = config
        self.dimension = d = config["dimension"]
        self.options = settings(**config["amr"])
        self.max_level = self.options["max_level"]
        counts = np.array(config["counts_xyz"], dtype=np.int64)
        capacity = self.options["max_cells"]
        if np.prod(counts) * 2 ** (d * self.options["min_level"]) > capacity:
            raise ValueError("AMR capacity cannot cover the minimum level")
        if keys is None:
            indices = np.indices(tuple(counts[::-1])).reshape(d, -1)[::-1].T
            keys = np.insert(indices, 0, 0, axis=1)
        keys = np.asarray(keys)
        if (
            keys.ndim != 2
            or keys.shape[1] != d + 1
            or keys.dtype.kind not in "iu"
            or not 0 < len(keys) <= capacity
        ):
            raise ValueError("Invalid adaptive leaf keys/count")
        keys = keys.astype(np.int64)
        self.keys = keys = keys[canonical_order(keys)]
        self.levels = levels = keys[:, 0]
        if np.any((levels < 0) | (levels > self.max_level)):
            raise ValueError("Leaf level is outside configured bounds")
        if np.any(keys[:, 1:] < 0) or np.any(
            keys[:, 1:] >= counts * 2 ** levels[:, None]
        ):
            raise ValueError("Leaf indices are outside the domain")
        self.total = counts * 2**self.max_level
        self._stride = np.concatenate(([1], np.cumprod(self.total)))
        self._codes = self._encode(levels, keys[:, 1:])
        self._validate_cover(counts)

        scale = 2 ** (self.max_level - levels)[:, None]
        low = keys[:, 1:] * scale
        self.unit = np.array(config["lengths_xyz"]) / self.total
        self.origin = np.array(config["origins_xyz"])
        self.low = self.origin + low * self.unit
        self.high = self.origin + (low + scale) * self.unit
        self.centers = 0.5 * (self.low + self.high)
        self.widths = self.high - self.low
        self.volumes = volume(config, self.low, self.high)
        if not np.isfinite(self.volumes).all() or np.any(self.volumes <= 0):
            raise ValueError("Nonpositive adaptive volumes")
        self.divergence = np.stack(
            [
                (
                    area(config, k, self.high[:, k], self.low, self.high)
                    - area(config, k, self.low[:, k], self.low, self.high)
                )
                / self.volumes
                for k in range(d)
            ]
        )
        self._topology(counts, low, scale)
        self._incidence()

    def _encode(self, level, index):
        # Codes increase in canonical order, so lookups use bisection.
        return level * self._stride[-1] + index @ self._stride[:-1]

    def _find(self, level, index):
        """Leaf numbers with these keys, or -1 where absent."""
        code = self._encode(level, index)
        position = np.searchsorted(self._codes, code)
        position[position == len(self._codes)] = 0
        return np.where(self._codes[position] == code, position, -1)

    def _validate_cover(self, counts):
        if np.any(np.diff(self._codes) == 0):
            raise ValueError("Duplicate leaf keys")
        level, index = self.levels, self.keys[:, 1:]
        ids = np.arange(len(level))
        for _ in range(self.max_level):
            ids = ids[level[ids] > 0]
            level = level - 1
            index = index // 2
            if len(ids) and np.any(self._find(level[ids], index[ids]) >= 0):
                raise ValueError("Overlapping adaptive cells")
        root = self.keys[:, 1:] // 2 ** self.levels[:, None]
        strides = np.concatenate(([1], np.cumprod(counts)[:-1]))
        covered = np.bincount(
            root @ strides,
            0.5 ** (self.dimension * self.levels),
            minlength=int(np.prod(counts)),
        )
        if np.any(covered != 1):
            raise ValueError("Adaptive leaves leave domain holes")

    def _topology(self, counts, low, scale):
        c, d = self.config, self.dimension
        levels, index = self.levels, self.keys[:, 1:]
        everything = np.arange(len(levels))
        left, right, lows, highs, position = [], [], [], [], []
        self.ranges, start = [], 0

        def emit(i, j, lo, hi, at):
            left.append(i)
            right.append(j)
            lows.append(lo)
            highs.append(hi)
            position.append(at)

        for k in range(d):
            first = len(left)
            neighbor = index.copy()
            neighbor[:, k] += 1
            extent = counts[k] * 2**levels
            outside = neighbor[:, k] == extent
            high = low + scale
            if c["face_boundaries"][2 * k]["type"] == "periodic":
                neighbor[outside, k] = 0
                ids = everything
            else:
                ids = everything[~outside]
                edge = everything[outside]
                none = np.full(len(edge), -1)
                emit(edge, none, low[edge], high[edge], high[edge, k])
                edge = everything[index[:, k] == 0]
                none = np.full(len(edge), -1)
                emit(none, edge, low[edge], high[edge], low[edge, k])
            # The neighbor is at the same level, one coarser or one
            # finer; anything else violates the 2:1 balance.
            found = self._find(levels[ids], neighbor[ids])
            coarser = (found < 0) & (levels[ids] > 0)
            some = ids[coarser]
            found[coarser] = self._find(levels[some] - 1, neighbor[some] // 2)
            whole = found >= 0
            some = ids[whole]
            emit(some, found[whole], low[some], high[some], high[some, k])
            some = ids[~whole]
            if len(some):
                half = scale[some] // 2
                for bits in child_offsets(d):
                    if bits[k]:
                        continue
                    found = self._find(
                        levels[some] + 1, 2 * neighbor[some] + bits
                    )
                    if np.any(found < 0):
                        raise ValueError(
                            "Adaptive mesh must be face-balanced 2:1"
                        )
                    lo = low[some] + bits * half
                    emit(some, found, lo, lo + half, high[some, k])
            count = sum(len(v) for v in left[first:])
            self.ranges.append(slice(start, start + count))
            start += count
        self.left, self.right = np.concatenate(left), np.concatenate(right)
        self.directions = np.repeat(
            np.arange(d), [r.stop - r.start for r in self.ranges]
        )
        self.sides = (self.right < 0).astype(int) - (self.left < 0)
        self.interior = self.sides == 0
        self.face_low = self.origin + np.concatenate(lows) * self.unit
        self.face_high = self.origin + np.concatenate(highs) * self.unit
        position = np.concatenate(position)
        center = 0.5 * (self.face_low + self.face_high)
        self.face_areas = np.empty(len(self.left))
        for k, r in enumerate(self.ranges):
            center[r, k] = self.origin[k] + position[r] * self.unit[k]
            self.face_areas[r] = area(
                c, k, center[r, k], self.face_low[r], self.face_high[r]
            )
        self.offset_left = center - self.centers[self.left]
        self.offset_right = center - self.centers[self.right]
        for k, r in enumerate(self.ranges):
            # Normal offsets are exact half widths, also across a
            # periodic seam.
            self.offset_left[r, k] = 0.5 * self.widths[self.left[r], k]
            self.offset_right[r, k] = -0.5 * self.widths[self.right[r], k]
        self.displacement = self.offset_left - self.offset_right
        lower, upper = self.left < 0, self.right < 0
        self.displacement[lower] = -2 * self.offset_right[lower]
        self.displacement[upper] = 2 * self.offset_left[upper]

    def _incidence(self):
        """Leaf-face pairs sorted by leaf for segment reductions."""
        on_left = np.flatnonzero(self.left >= 0)
        on_right = np.flatnonzero(self.right >= 0)
        cells = np.concatenate((self.left[on_left], self.right[on_right]))
        order = np.argsort(cells, kind="stable")
        self.pair_cells = cells[order]
        self.pair_starts = np.flatnonzero(np.diff(self.pair_cells, prepend=-1))
        # Positions in the concatenation of all left and right states.
        self.pair_faces = np.concatenate(
            (on_left, on_right + len(self.left))
        )[order]
        self.pair_offsets = np.concatenate(
            (self.offset_left, self.offset_right)
        )[self.pair_faces].T
        delta = self.displacement.T
        self.weighted_displacement = delta / np.sum(delta**2, axis=0)
        matrix = self.gather(
            np.add,
            (delta[:, None] * self.weighted_displacement[None]).reshape(
                self.dimension**2, -1
            ),
        )
        self.inverse = np.linalg.inv(
            matrix.T.reshape(-1, self.dimension, self.dimension)
        ).transpose(1, 2, 0)

    def gather(self, operation, values, right=None):
        """Reduce face values over the faces of every leaf.

        ``right`` optionally gives different values seen by the leaf on
        the right side of each face.
        """
        both = np.concatenate(
            (values, values if right is None else right), axis=-1
        )
        return operation.reduceat(
            both[..., self.pair_faces], self.pair_starts, axis=-1
        )

    def gradients(self, values, left, right):
        """Least-squares slopes with a cellwise extrema limiter.

        ``left``/``right`` are the unreconstructed face states. Returns
        ``gradient[direction, component, leaf]`` and the reconstructed
        ``left`` and ``right`` increments.
        """
        difference = right - left
        vector = np.stack(
            [
                self.gather(np.add, w * difference)
                for w in self.weighted_displacement
            ]
        )
        gradient = np.einsum("ijn,jvn->ivn", self.inverse, vector)
        low = np.minimum(values, self.gather(np.minimum, right, left))
        high = np.maximum(values, self.gather(np.maximum, right, left))
        change = sum(
            offset * g[:, self.pair_cells]
            for offset, g in zip(self.pair_offsets, gradient)
        )
        allowed = np.where(
            change >= 0,
            (high - values)[:, self.pair_cells],
            (low - values)[:, self.pair_cells],
        )
        ratio = np.ones_like(change)
        np.divide(allowed, change, out=ratio, where=abs(change) > 1e-14)
        theta = np.minimum(
            1.0, np.minimum.reduceat(ratio, self.pair_starts, axis=1)
        )
        gradient *= theta
        change *= theta[:, self.pair_cells]
        increments = np.zeros((len(values), 2 * len(self.left)))
        increments[:, self.pair_faces] = change
        return gradient, *np.split(increments, 2, axis=1)

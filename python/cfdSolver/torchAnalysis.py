"""Exact references, error norms, conservation and exit diagnostics.

Every function works on sessions from any language's checkpoints. The
MATLAB functions have the same names in camel case, such as
``torchExactRiemann``.
"""

from pathlib import Path

import numpy as np

from .torchGeometry import coordinates, map_points
from .torchPhysics import primitive


def exact_riemann(
    x_grid: np.ndarray,
    t: float = 0.2,
    x0: float = 0.5,
    gamma: float = 1.4,
    rho_l: float = 1.0,
    u_l: float = 0.0,
    p_l: float = 1.0,
    rho_r: float = 0.125,
    u_r: float = 0.0,
    p_r: float = 0.1,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ideal-gas Riemann solution (Toro, chapter 4) at time ``t``.

    Returns density, velocity and pressure at ``x_grid`` for a
    discontinuity initially at ``x0``. Vacuum is unsupported.
    """
    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or not np.isfinite(x_grid).all():
        raise ValueError("x_grid must be a finite one-dimensional array")
    if (
        not np.isfinite(
            [t, x0, gamma, rho_l, u_l, p_l, rho_r, u_r, p_r, tol]
        ).all()
        or t < 0
        or gamma <= 1
        or min(rho_l, p_l, rho_r, p_r, tol) <= 0
        or not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
    ):
        raise ValueError(
            (
                "Require physical Riemann states, gamma > 1, t >= 0 and "
                "positive iteration controls"
            )
        )
    if t == 0:
        rho = np.where(x_grid <= x0, rho_l, rho_r)
        u = np.where(x_grid <= x0, u_l, u_r)
        p = np.where(x_grid <= x0, p_l, p_r)
        return rho, u, p

    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    if u_r - u_l >= 2.0 * (a_l + a_r) / (gamma - 1.0):
        raise ValueError("Vacuum-generating Riemann states are not supported")

    p_pv = 0.5 * (p_l + p_r) - 0.125 * (u_r - u_l) * (rho_l + rho_r) * (
        a_l + a_r
    )
    p_star = max(tol, p_pv)

    def f_k(p_val, p_k, rho_k, a_k):
        if p_val > p_k:
            a_const = 2.0 / ((gamma + 1.0) * rho_k)
            b_const = (gamma - 1.0) / (gamma + 1.0) * p_k
            return (p_val - p_k) * np.sqrt(a_const / (p_val + b_const))
        else:
            return (2.0 * a_k / (gamma - 1.0)) * (
                (p_val / p_k) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0
            )

    def df_k(p_val, p_k, rho_k, a_k):
        if p_val > p_k:
            a_const = 2.0 / ((gamma + 1.0) * rho_k)
            b_const = (gamma - 1.0) / (gamma + 1.0) * p_k
            return np.sqrt(a_const / (p_val + b_const)) * (
                1.0 - 0.5 * (p_val - p_k) / (p_val + b_const)
            )
        else:
            return (1.0 / (rho_k * a_k)) * (p_val / p_k) ** (
                -(gamma + 1.0) / (2.0 * gamma)
            )

    for _ in range(max_iter):
        f_val = (
            f_k(p_star, p_l, rho_l, a_l)
            + f_k(p_star, p_r, rho_r, a_r)
            + (u_r - u_l)
        )
        df_val = df_k(p_star, p_l, rho_l, a_l) + df_k(p_star, p_r, rho_r, a_r)
        p_next = p_star - f_val / df_val
        p_next = max(1e-10, p_next)
        if abs(p_next - p_star) / (0.5 * (p_next + p_star)) < tol:
            p_star = p_next
            break
        p_star = p_next
    else:
        raise RuntimeError("Exact Riemann pressure iteration did not converge")

    u_star = 0.5 * (u_l + u_r) + 0.5 * (
        f_k(p_star, p_r, rho_r, a_r) - f_k(p_star, p_l, rho_l, a_l)
    )

    rho_out = np.zeros_like(x_grid)
    u_out = np.zeros_like(x_grid)
    p_out = np.zeros_like(x_grid)

    left_is_shock = p_star > p_l
    right_is_shock = p_star > p_r
    c_val = (gamma - 1.0) / (gamma + 1.0)

    # Left wave speeds and star density
    if left_is_shock:
        s_shock_l = u_l - a_l * np.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * (p_star / p_l)
            + (gamma - 1.0) / (2.0 * gamma)
        )
        rho_star_l = (
            rho_l * (p_star / p_l + c_val) / (1.0 + c_val * p_star / p_l)
        )
        s_head_l = s_shock_l
        s_tail_l = s_shock_l
    else:
        s_head_l = u_l - a_l
        a_star_l = a_l * (p_star / p_l) ** ((gamma - 1.0) / (2.0 * gamma))
        s_tail_l = u_star - a_star_l
        rho_star_l = rho_l * (p_star / p_l) ** (1.0 / gamma)

    # Right wave speeds and star density
    if right_is_shock:
        s_shock_r = u_r + a_r * np.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * (p_star / p_r)
            + (gamma - 1.0) / (2.0 * gamma)
        )
        rho_star_r = (
            rho_r * (p_star / p_r + c_val) / (1.0 + c_val * p_star / p_r)
        )
        s_head_r = s_shock_r
        s_tail_r = s_shock_r
    else:
        s_head_r = u_r + a_r
        a_star_r = a_r * (p_star / p_r) ** ((gamma - 1.0) / (2.0 * gamma))
        s_tail_r = u_star + a_star_r
        rho_star_r = rho_r * (p_star / p_r) ** (1.0 / gamma)

    s_contact = u_star
    xi = (x_grid - x0) / t

    for i, s_val in enumerate(xi):
        if s_val < s_contact:
            # Left of contact discontinuity
            if left_is_shock:
                if s_val < s_shock_l:
                    rho_out[i], u_out[i], p_out[i] = rho_l, u_l, p_l
                else:
                    rho_out[i], u_out[i], p_out[i] = rho_star_l, u_star, p_star
            else:
                if s_val < s_head_l:
                    rho_out[i], u_out[i], p_out[i] = rho_l, u_l, p_l
                elif s_val <= s_tail_l:
                    u_fan = (2.0 / (gamma + 1.0)) * (
                        a_l + 0.5 * (gamma - 1.0) * u_l + s_val
                    )
                    a_fan = (2.0 / (gamma + 1.0)) * (
                        a_l + 0.5 * (gamma - 1.0) * (u_l - s_val)
                    )
                    rho_out[i] = rho_l * (a_fan / a_l) ** (2.0 / (gamma - 1.0))
                    u_out[i] = u_fan
                    p_out[i] = p_l * (a_fan / a_l) ** (
                        (2.0 * gamma) / (gamma - 1.0)
                    )
                else:
                    rho_out[i], u_out[i], p_out[i] = rho_star_l, u_star, p_star
        else:
            # Right of contact discontinuity
            if right_is_shock:
                if s_val < s_shock_r:
                    rho_out[i], u_out[i], p_out[i] = rho_star_r, u_star, p_star
                else:
                    rho_out[i], u_out[i], p_out[i] = rho_r, u_r, p_r
            else:
                if s_val <= s_tail_r:
                    rho_out[i], u_out[i], p_out[i] = rho_star_r, u_star, p_star
                elif s_val < s_head_r:
                    u_fan = (2.0 / (gamma + 1.0)) * (
                        -a_r + 0.5 * (gamma - 1.0) * u_r + s_val
                    )
                    a_fan = (2.0 / (gamma + 1.0)) * (
                        a_r - 0.5 * (gamma - 1.0) * (u_r - s_val)
                    )
                    rho_out[i] = rho_r * (a_fan / a_r) ** (2.0 / (gamma - 1.0))
                    u_out[i] = u_fan
                    p_out[i] = p_r * (a_fan / a_r) ** (
                        (2.0 * gamma) / (gamma - 1.0)
                    )
                else:
                    rho_out[i], u_out[i], p_out[i] = rho_r, u_r, p_r

    return rho_out, u_out, p_out


def error_norms(numerical, exact):
    """Discrete L1, L2 and L-infinity norms of the difference."""
    diff = np.abs(np.asarray(numerical) - np.asarray(exact))
    return (
        float(np.mean(diff)),
        float(np.sqrt(np.mean(diff**2))),
        float(np.max(diff)),
    )


def riemann_states(name):
    """Left/right primitive states, interface and gamma of a 1D Riemann
    preset.
    """
    from .torchPresets import get_preset

    preset = get_preset(name)
    if preset["dimension"] != 1 or not preset.get("riemann"):
        raise ValueError(f"{name!r} is not a 1D Riemann preset")
    (region,) = preset["regions"]
    right = preset["background"]
    left = dict(right, **region["state"])
    return dict(
        rho_l=left["density"],
        u_l=left["velocity"][0],
        p_l=left["pressure"],
        rho_r=right["density"],
        u_r=right["velocity"][0],
        p_r=right["pressure"],
        x0=region["below"],
        gamma=preset["gamma"],
    )


def riemann_reference(session, name, points=None):
    """Exact solution for a 1D Riemann-preset session.

    Returns ``(x, rho, u, p)`` at the cell centers, or at ``points``.
    The session must be inert, uniform and not yet past the time when
    waves reach the domain boundaries.
    """
    c = session.config
    if c["dimension"] != 1 or c["reactive"] or hasattr(session, "mesh"):
        raise ValueError("Exact Riemann references need inert 1D sessions")
    states = riemann_states(name)
    origin, length = c["origins_xyz"][0], c["lengths_xyz"][0]
    if points is None:
        n = c["counts_xyz"][0]
        points = origin + (np.arange(n) + 0.5) * length / n
    states["x0"] = origin + states["x0"] * length
    states["gamma"] = c["gamma"]
    rho, u, p = exact_riemann(np.asarray(points), session.time, **states)
    return np.asarray(points), rho, u, p


def riemann_errors(session, name):
    """Density, velocity and pressure error norms against the exact
    Riemann solution.
    """
    _, rho, u, p = riemann_reference(session, name)
    numerical = session.primitive
    return {
        field: dict(zip(("l1", "l2", "linf"), error_norms(value, exact)))
        for field, value, exact in (
            ("density", numerical[0], rho),
            ("velocity", numerical[1], u),
            ("pressure", numerical[2], p),
        )
    }


def convergence_study(
    name="sod_standard", cells=(50, 100, 200, 400), **options
):
    """Density L1 errors and observed orders on a 1D Riemann preset."""
    from .torchSession import Simulation

    rows = []
    previous = None
    for n in cells:
        session = Simulation.preset(name, [n], **options)
        session.run()
        session.close()
        l1, l2, linf = error_norms(
            session.primitive[0], riemann_reference(session, name)[1]
        )
        order = (
            None
            if previous is None
            else float(np.log(previous[1] / l1) / np.log(n / previous[0]))
        )
        rows.append(
            dict(
                cells=int(n),
                steps=session.steps,
                l1=l1,
                l2=l2,
                linf=linf,
                observed_order_l1=order,
            )
        )
        previous = (n, l1)
    return dict(preset=name, options=_plain(options), results=rows)


def _plain(options):
    return {
        k: v
        for k, v in options.items()
        if isinstance(v, (str, int, float, bool))
    }


def conservation_report(session):
    """Integrated totals and balance residuals of a session.

    The residual is ``current - initial + outward_flux - sources`` per
    conservative component; it vanishes up to roundoff.
    """
    initial = np.asarray(session.initial_integral, dtype=float)
    current = np.asarray(session.integral, dtype=float)
    residual = np.asarray(session.balance_residual, dtype=float)
    scale = np.maximum(np.abs(initial), 1e-300)
    names = (
        ["mass"]
        + [f"momentum_{a}" for a in "xyz"[: session.config["dimension"]]]
        + ["energy"]
    )
    return dict(
        time=float(session.time),
        steps=int(session.steps),
        components=names,
        initial=initial.tolist(),
        current=current.tolist(),
        outward_flux=np.asarray(session.boundary_integral).tolist(),
        sources=np.asarray(session.source_integral).tolist(),
        residual=residual.tolist(),
        mass_change_relative=float((current[0] - initial[0]) / scale[0]),
        mass_residual_relative=float(residual[0] / scale[0]),
    )


def exit_thrust(session, face="y_max", ambient_pressure=101325.0):
    """Momentum thrust through one face of a uniform session.

    Integrates ``(rho*u_n**2 + p - p_ambient) * area`` over the boundary
    cell layer adjacent to ``face``, with ``u_n`` the outward normal
    velocity and exact metric face areas. In 2D the result is per unit
    depth [N/m]; in 3D it is a force [N]; in 1D it is per unit area.
    """
    from .torchBoundaries import face_keys

    if hasattr(session, "mesh"):
        raise ValueError("Exit thrust needs a uniform session")
    if not np.isfinite(ambient_pressure) or ambient_pressure < 0:
        raise ValueError("Ambient pressure must be finite and nonnegative")
    c = session.config
    dim = c["dimension"]
    keys = face_keys(dim)
    if face not in keys:
        raise ValueError(f"Face must be one of {keys}")
    position = keys.index(face)
    direction, high = position // 2, position % 2 == 1
    axis = dim - 1 - direction
    index = -1 if high else 0
    p = primitive(session.state, session.gamma)
    layer = np.take(p, index, axis=axis + 1)
    normal = layer[direction + 1] * (1 if high else -1)
    area = np.take(session.metrics.areas[direction], index, axis=axis)
    return float(
        np.sum((layer[0] * normal**2 + layer[-1] - ambient_pressure) * area)
    )


class Probes:
    """Time histories of the cells that contain fixed points.

    ``points`` are logical coordinates in x,y,z order. A wave arrives
    when the pressure first reaches twice its initial value; the time is
    interpolated between steps.
    """

    def __init__(self, session, points):
        c = session.config
        self.points = np.array(points, dtype=float)
        if self.points.ndim == 1 and c["dimension"] == 1:
            self.points = self.points[:, None]
        low = np.array(c["origins_xyz"])
        high = low + c["lengths_xyz"]
        if (
            self.points.ndim != 2
            or self.points.shape[1] != c["dimension"]
            or not np.all((self.points >= low) & (self.points < high))
        ):
            raise ValueError("Probes need one point inside the domain each")
        self.config = c
        self.rows = []
        self.arrival = [None] * len(self.points)
        self.record(session)

    def _cells(self, session):
        c = session.config
        counts = np.array(c["counts_xyz"])
        place = (self.points - c["origins_xyz"]) / c["lengths_xyz"] * counts
        if not hasattr(session, "mesh"):
            index = np.minimum(place.astype(int), counts - 1)
            return np.ravel_multi_index(tuple(index.T[::-1]), counts[::-1])
        keys = session.mesh.keys
        scale = 2.0 ** keys[:, :1]
        return [
            int(np.flatnonzero((keys[:, 1:] == np.floor(x * scale)).all(1))[0])
            for x in place
        ]

    def record(self, session):
        """Store the current state at every point."""
        cells = self._cells(session)
        p = session.primitive.reshape(len(session.state), -1)[:, cells]
        q = [f.reshape(1, -1)[:, cells] for f in session.fractions]
        row = session.time, np.concatenate((p, *q))
        for k, arrived in enumerate(self.arrival):
            if arrived is None and self.rows:
                level = 2 * self.rows[0][1][self.config["dimension"] + 1, k]
                time, old = self.rows[-1]
                before = old[self.config["dimension"] + 1, k]
                now = p[-1, k]
                if now >= level:
                    self.arrival[k] = float(
                        time
                        + (row[0] - time) * (level - before) / (now - before)
                    )
        self.rows.append(row)

    def report(self):
        """Peak pressures, arrivals and speeds between the points."""
        pressure = np.array(
            [v[self.config["dimension"] + 1] for _, v in self.rows]
        )
        place = np.zeros((len(self.points), 3))
        place[:, : self.points.shape[1]] = self.points
        place = map_points(self.config, place)
        speeds = []
        for k in range(len(self.points) - 1):
            first, second = self.arrival[k: k + 2]
            distance = float(np.linalg.norm(place[k + 1] - place[k]))
            valid = None not in (first, second) and first != second
            speeds.append(
                distance / abs(second - first) if valid else None
            )
        return dict(
            points=self.points.tolist(),
            peak_pressure=pressure.max(axis=0).tolist(),
            arrival_time=self.arrival,
            wave_speed=speeds,
        )

    def write(self, path):
        """CSV with one row per step and point."""
        names = ["u_" + a for a in coordinates(self.config)]
        names = ["time", "probe", "rho", *names, "p", "lambda", "beta"]
        width = 2 + len(self.rows[0][1])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(",".join(names[:width]) + "\n")
            for time, values in self.rows:
                for k in range(len(self.points)):
                    cells = [f"{v:.17g}" for v in values[:, k]]
                    handle.write(
                        ",".join([f"{time:.17g}", str(k), *cells]) + "\n"
                    )
        return str(path)

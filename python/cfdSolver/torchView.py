"""Session fields, physical maps, leaf polygons and volume slices.

Shared by the desktop and by figure export; nothing here owns a window
or changes the global Matplotlib backend.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib import cm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .torchGeometry import axes, coordinates, map_points
from .torchPhysics import temperature


@dataclass
class Plane:
    values: np.ndarray
    vertices: np.ndarray
    map_x: np.ndarray
    map_y: np.ndarray
    profile_x: np.ndarray
    profile: np.ndarray
    x_label: str
    y_label: str
    field_label: str
    slice_label: str


def fields(session):
    names = ["Pressure", "Density", "Speed"]
    names += ["Velocity " + a for a in coordinates(session.config)]
    if hasattr(session, "mesh"):
        names += ["Refinement level", "Cell volume"]
    if session.lam is not None:
        names += ["Temperature", "Reactant fraction"]
    if session.beta is not None:
        names.append("Induction fraction")
    return names


def field_values(session, name):
    if hasattr(session, "mesh"):
        if name == "Refinement level":
            return session.mesh.levels.astype(float), "Refinement level"
        if name == "Cell volume":
            return session.mesh.volumes, "Metric cell volume"
    p = session.primitive
    if name == "Pressure":
        return p[-1], "Pressure [Pa]"
    if name == "Density":
        return p[0], "Density [kg/m³]"
    if name == "Speed":
        return np.sqrt(np.sum(p[1:-1] ** 2, axis=0)), "Speed [m/s]"
    if name.startswith("Velocity "):
        direction = coordinates(session.config).index(name[9:])
        return p[direction + 1], name + " [m/s]"
    if name == "Temperature" and session.lam is not None:
        c = session.config["chemistry"]
        return temperature(session.state, session.lam, c), "Temperature [K]"
    if name == "Reactant fraction" and session.lam is not None:
        return session.lam, "Unburned fraction"
    if name == "Induction fraction" and session.beta is not None:
        return session.beta, "Induction fraction"
    raise ValueError("This field is unavailable in the current simulation")


def coordinate_label(name):
    return name + " [rad]" if name in ("theta", "phi") else name + " [m]"


def session_plane(session, name="Pressure", normal=2, index=None):
    if hasattr(session, "mesh"):
        return adaptive_plane(session, name, normal, index)
    c = session.config
    dim = c["dimension"]
    names = coordinates(c)
    edges = axes(c)
    centers = [(a[:-1] + a[1:]) / 2 for a in edges]
    values, field_label = field_values(session, name)
    if dim == 1:
        return Plane(
            values,
            np.empty((0, 3)),
            edges[0],
            np.zeros_like(edges[0]),
            centers[0],
            values,
            coordinate_label(names[0]),
            "",
            field_label,
            "Radial profile" if names[0] == "r" else "Profile",
        )
    remaining = list(range(dim))
    selected = "2D field"
    if dim == 3:
        if normal not in (0, 1, 2):
            raise ValueError("Select a valid slice axis")
        count = c["counts_xyz"][normal]
        index = count // 2 if index is None else index
        if not isinstance(index, (int, np.integer)) or not 0 <= index < count:
            raise ValueError("Slice index is outside the mesh")
        values = np.take(values, index, axis=2 - normal)
        remaining.remove(normal)
        selected = f"{names[normal]} = {centers[normal][index]:.6g} " + (
            "rad" if names[normal] in ("theta", "phi") else "m"
        )
    horizontal, vertical = remaining
    xx, yy = np.meshgrid(edges[horizontal], edges[vertical])
    logical = np.zeros((*xx.shape, 3))
    logical[..., horizontal] = xx
    logical[..., vertical] = yy
    if dim == 3:
        logical[..., normal] = centers[normal][index]
    points = map_points(c, logical.reshape(-1, 3)).reshape(logical.shape)
    map_x, map_y = xx, yy
    x_label = coordinate_label(names[horizontal])
    y_label = coordinate_label(names[vertical])
    if dim == 2 and c.get("geometry", "cartesian") != "cartesian":
        pair = (
            (0, 2) if c["geometry"] in ("cylindrical", "spherical") else (0, 1)
        )
        map_x, map_y = points[..., pair[0]], points[..., pair[1]]
        x_label, y_label = "xyz"[pair[0]] + " [m]", "xyz"[pair[1]] + " [m]"
    middle = values.shape[0] // 2
    return Plane(
        values,
        points,
        map_x,
        map_y,
        centers[horizontal],
        values[middle],
        x_label,
        y_label,
        field_label,
        selected,
    )


def draw_session(
    figure,
    session,
    name="Pressure",
    normal=2,
    index=None,
    mode="Map",
    reference=None,
):
    """Replace Figure artists without changing the global backend.

    ``reference`` is an optional ``(x, values, label)`` curve drawn over
    1D profiles, such as an exact Riemann solution.
    """
    if hasattr(session, "mesh"):
        plane = _draw_adaptive(figure, session, name, normal, index, mode)
        if reference is not None and session.config["dimension"] == 1:
            _overlay(figure.axes[0], reference)
        return plane
    plane = session_plane(session, name, normal, index)
    figure.clear()
    dim = session.config["dimension"]
    if dim == 1:
        axis = figure.add_subplot(111)
        axis.plot(plane.profile_x, plane.profile, ".-", label="TORCH")
        axis.set(xlabel=plane.x_label, ylabel=plane.field_label)
        axis.grid(True)
        if reference is not None:
            _overlay(axis, reference)
    else:
        grid = figure.add_gridspec(2, 1, height_ratios=(3, 1))
        lower = float(np.min(plane.values))
        upper = float(np.max(plane.values))
        if lower == upper:
            delta = max(1.0, abs(lower)) * 1e-9
            lower, upper = lower - delta, upper + delta
        norm = Normalize(lower, upper)
        if mode == "3D plane":
            axis = figure.add_subplot(grid[0], projection="3d")
            p = plane.vertices
            axis.plot_surface(
                p[..., 0],
                p[..., 1],
                p[..., 2],
                facecolors=cm.viridis(norm(plane.values)),
                rstride=1,
                cstride=1,
                shade=False,
            )
            axis.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
            mappable = ScalarMappable(norm=norm, cmap="viridis")
        else:
            axis = figure.add_subplot(grid[0])
            mappable = axis.pcolormesh(
                plane.map_x,
                plane.map_y,
                plane.values,
                shading="flat",
                cmap="viridis",
                norm=norm,
            )
            axis.set(xlabel=plane.x_label, ylabel=plane.y_label)
            _equal_lengths(axis)
        _colorbar(figure, axis, mappable, plane.field_label)
        profile = figure.add_subplot(grid[1])
        profile.plot(plane.profile_x, plane.profile)
        profile.set(
            xlabel=coordinate_label(
                coordinates(session.config)[
                    next(d for d in range(dim) if dim == 2 or d != normal)
                ]
            ),
            ylabel=plane.field_label,
            title="Slice centerline",
        )
        profile.grid(True)
    figure.suptitle(
        f"{plane.slice_label} | t={session.time:.6g} s | step {session.steps}"
    )
    figure.tight_layout(pad=1.8)
    return plane


def _equal_lengths(axis):
    """Use one scale for both axes of a map if both are lengths."""
    labels = axis.get_xlabel(), axis.get_ylabel()
    if all(label.endswith("[m]") for label in labels):
        axis.set_aspect("equal", adjustable="box")


def _colorbar(figure, axis, mappable, label):
    """Attach the bar to 2D axes, so equal-aspect maps stay centered."""
    if axis.name == "3d":
        figure.colorbar(mappable, ax=axis, label=label, pad=0.08)
    else:
        bar = axis.inset_axes([1.03, 0, 0.04, 1])
        figure.colorbar(mappable, cax=bar, label=label)


def _overlay(axis, reference):
    x, values, label = reference
    axis.plot(x, values, "k--", linewidth=1.2, label=label)
    axis.legend()


def slice_count(session, normal):
    count = session.config["counts_xyz"][normal]
    if hasattr(session, "mesh"):
        count *= 2 ** session.config["amr"]["max_level"]
    return count


def adaptive_plane(session, name, normal, index):
    c, mesh = session.config, session.mesh
    d, names = c["dimension"], coordinates(c)
    values, label = field_values(session, name)
    if d == 1:
        order = np.argsort(mesh.centers[:, 0])
        return Plane(
            values[order],
            np.empty((0, 3)),
            mesh.centers[order, 0],
            np.zeros(len(order)),
            mesh.centers[order, 0],
            values[order],
            coordinate_label(names[0]),
            "",
            label,
            "Adaptive profile",
        )
    remaining = list(range(d))
    mask = np.ones(len(values), dtype=bool)
    selected, position = "Adaptive 2D field", 0.0
    if d == 3:
        if normal not in (0, 1, 2):
            raise ValueError("Select a valid slice axis")
        count = slice_count(session, normal)
        index = count // 2 if index is None else index
        if not isinstance(index, (int, np.integer)) or not 0 <= index < count:
            raise ValueError("Slice index is outside the mesh")
        position = (
            c["origins_xyz"][normal]
            + (index + 0.5) * c["lengths_xyz"][normal] / count
        )
        mask = (mesh.low[:, normal] <= position) & (
            position < mesh.high[:, normal]
        )
        remaining.remove(normal)
        selected = f"Adaptive slice: {names[normal]} = {position:.6g}"
    h, v = remaining
    low, high = mesh.low[mask], mesh.high[mask]
    logical = np.zeros((len(low), 4, 3))
    logical[:, :, h] = np.column_stack(
        (low[:, h], high[:, h], high[:, h], low[:, h])
    )
    logical[:, :, v] = np.column_stack(
        (low[:, v], low[:, v], high[:, v], high[:, v])
    )
    if d == 3:
        logical[:, :, normal] = position
    points = map_points(c, logical.reshape(-1, 3)).reshape(-1, 4, 3)
    mx, my = logical[:, :, h], logical[:, :, v]
    xl, yl = coordinate_label(names[h]), coordinate_label(names[v])
    if d == 2 and c["geometry"] != "cartesian":
        pair = (
            (0, 2) if c["geometry"] in ("cylindrical", "spherical") else (0, 1)
        )
        mx, my = points[:, :, pair[0]], points[:, :, pair[1]]
        xl, yl = "xyz"[pair[0]] + " [m]", "xyz"[pair[1]] + " [m]"
    middle = c["origins_xyz"][v] + 0.5 * c["lengths_xyz"][v]
    profile = mask & (mesh.low[:, v] <= middle) & (middle < mesh.high[:, v])
    ids = np.flatnonzero(profile)
    ids = ids[np.argsort(mesh.centers[ids, h])]
    return Plane(
        values[mask],
        points,
        mx,
        my,
        mesh.centers[ids, h],
        values[ids],
        xl,
        yl,
        label,
        selected,
    )


def _draw_adaptive(figure, session, name, normal, index, mode):
    p = adaptive_plane(session, name, normal, index)
    figure.clear()
    if session.config["dimension"] == 1:
        ax = figure.add_subplot(111)
        ax.plot(p.profile_x, p.profile, ".-")
        ax.set(xlabel=p.x_label, ylabel=p.field_label)
        ax.grid(True)
    else:
        grid = figure.add_gridspec(2, 1, height_ratios=(3, 1))
        lo, hi = float(np.min(p.values)), float(np.max(p.values))
        if lo == hi:
            delta = max(1.0, abs(lo)) * 1e-9
            lo, hi = lo - delta, hi + delta
        norm = Normalize(lo, hi)
        if mode == "3D plane":
            ax = figure.add_subplot(grid[0], projection="3d")
            artist = Poly3DCollection(
                p.vertices,
                cmap="viridis",
                norm=norm,
                edgecolor=(0, 0, 0, 0.15),
                linewidth=0.2,
            )
            ax.add_collection3d(artist)
            pts = p.vertices.reshape(-1, 3)
            ax.auto_scale_xyz(pts[:, 0], pts[:, 1], pts[:, 2])
            span = np.ptp(pts, axis=0)
            ax.set_box_aspect(np.maximum(span, max(span) * 1e-6))
            ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
        else:
            ax = figure.add_subplot(grid[0])
            polys = np.stack((p.map_x, p.map_y), axis=-1)
            artist = PolyCollection(
                polys,
                cmap="viridis",
                norm=norm,
                edgecolor=(0, 0, 0, 0.15),
                linewidth=0.2,
            )
            ax.add_collection(artist)
            ax.autoscale_view()
            ax.set(xlabel=p.x_label, ylabel=p.y_label)
            _equal_lengths(ax)
        artist.set_array(p.values)
        _colorbar(figure, ax, artist, p.field_label)
        ax = figure.add_subplot(grid[1])
        ax.plot(p.profile_x, p.profile, ".-")
        names = coordinates(session.config)
        h = next(
            k for k in range(len(names)) if len(names) == 2 or k != normal
        )
        ax.set(
            xlabel=coordinate_label(names[h]),
            ylabel=p.field_label,
            title="Slice centerline (leaf centers)",
        )
        ax.grid(True)
    figure.suptitle(
        f"{p.slice_label} | t={session.time:.6g} s | "
        f"{len(session.mesh.keys)} leaves | step {session.steps}"
    )
    figure.tight_layout(pad=1.8)
    return p

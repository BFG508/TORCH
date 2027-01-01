"""Figure export for sessions, checkpoints and recorded frames."""

from pathlib import Path


EXACT_FIELDS = {"Density": 1, "Pressure": 3}


def riemann_curve(session, preset, points, field):
    """Exact Riemann ``(x, values, label)`` for a 1D field, or None."""
    from .torchAnalysis import riemann_reference
    from .torchGeometry import coordinates

    index = EXACT_FIELDS.get(field)
    if field == "Velocity " + coordinates(session.config)[0]:
        index = 2
    if index is None:
        return None
    values = riemann_reference(session, preset, points)
    return values[0], values[index], "Exact Riemann"


def save_figure(
    prefix,
    session,
    *,
    field="Pressure",
    normal=2,
    index=None,
    mode="Map",
    riemann=None,
    dpi=200,
):
    """Write ``prefix.png`` and ``prefix.svg``; return the PNG path.

    ``riemann`` is an optional ``(preset, points)`` pair that overlays
    the exact solution on 1D profiles.
    """
    from matplotlib.figure import Figure

    from .torchView import draw_session

    reference = None
    if riemann is not None and session.config["dimension"] == 1:
        reference = riemann_curve(session, riemann[0], riemann[1], field)
    figure = Figure(figsize=(8, 7 if session.config["dimension"] > 1 else 4))
    draw_session(figure, session, field, normal, index, mode, reference)
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    png = str(prefix) + ".png"
    figure.savefig(png, dpi=dpi)
    figure.savefig(str(prefix) + ".svg")
    return png

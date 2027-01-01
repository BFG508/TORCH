"""Normal Euler fluxes for reconstructed primitive face states.

Face states have components ``[rho, u_1, ..., u_d, p]`` in the local
orthonormal basis of the grid, so ``direction`` selects the normal
velocity and all remaining velocities are tangential. Both fluxes accept
any trailing array shape and one heat-capacity ratio per side, either
scalar or per face.
"""

import numpy as np

from .torchPhysics import FLUXES, conservative


def _physical_flux(p, q, normal):
    flux = q * p[normal]
    flux[normal] += p[-1]
    flux[-1] += p[normal] * p[-1]
    return flux


def rusanov_flux(left, right, gl, gr, direction):
    """Local Lax-Friedrichs (Rusanov) flux."""
    normal = direction + 1
    ql, qr = conservative(left, gl), conservative(right, gr)
    speed = np.maximum(
        abs(left[normal]) + np.sqrt(gl * left[-1] / left[0]),
        abs(right[normal]) + np.sqrt(gr * right[-1] / right[0]),
    )
    flux = _physical_flux(left, ql, normal)
    flux += _physical_flux(right, qr, normal)
    qr -= ql
    qr *= speed
    flux -= qr
    flux *= 0.5
    return flux


def hllc_flux(left, right, gl, gr, direction):
    """HLLC flux (Toro) with Davis wave-speed bounds.

    The contact wave carries every tangential velocity unchanged, which
    keeps shear layers and species interfaces sharp. The contact speed
    always lies strictly between the Davis bounds, so its sign selects
    the only side that contributes to each face.
    """
    normal = direction + 1
    rl, rr = left[0], right[0]
    ul, ur = left[normal], right[normal]
    cl = np.sqrt(gl * left[-1] / rl)
    cr = np.sqrt(gr * right[-1] / rr)
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)
    ml = rl * (sl - ul)
    mr = rr * (sr - ur)
    star = (right[-1] - left[-1] + ul * ml - ur * mr) / (ml - mr)

    upwind = star >= 0
    p = np.where(upwind, left, right)
    gamma = gl if np.ndim(gl) == np.ndim(gr) == 0 and gl == gr else (
        np.where(upwind, gl, gr)
    )
    s = np.where(upwind, sl, sr)
    m = np.where(upwind, ml, mr)
    q = conservative(p, gamma)
    flux = _physical_flux(p, q, normal)
    factor = m / (s - star)
    # A supersonic face keeps the plain upwind flux.
    s = np.where(upwind, np.minimum(sl, 0.0), np.maximum(sr, 0.0))
    energy = q[-1] / p[0] + (star - p[normal]) * (star + p[-1] / m)
    p[0] = 1.0
    p[normal] = star
    p[-1] = energy
    p *= factor
    p -= q
    p *= s
    flux += p
    return flux


def flux_function(name):
    """Return the named normal flux."""
    if name == "hllc":
        return hllc_flux
    if name == "rusanov":
        return rusanov_flux
    raise ValueError(f"Unknown flux {name!r}; choose one of {FLUXES}")

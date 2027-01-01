"""TORCH reactive finite-volume CFD package.

Finite-volume Euler solver for inert and reduced reactive gas dynamics
in 1D, 2D and 3D on Cartesian, cylindrical, annular and spherical grids,
with conservative adaptive meshes, restartable HDF5 checkpoints and
VTK/XDMF output. The MATLAB implementation in ``matlab/`` exposes the
same features and reads and writes the same files.
"""

__version__ = "3.0.0"

from .torchAnalysis import (
    conservation_report,
    convergence_study,
    error_norms,
    exact_riemann,
    exit_thrust,
    riemann_errors,
    riemann_reference,
)
from .torchPhysics import (
    FLUXES,
    KINETIC_MODELS,
    LIMITERS,
    conservative,
    mixture_gamma,
    physical_state,
    primitive,
    react,
    temperature,
)
from .torchPresets import (
    TEMPLATES,
    get_preset,
    preset_names,
    preset_primitive,
    template_primitive,
)
from .torchSession import Simulation

__all__ = [
    "__version__",
    "Simulation",
    "FLUXES",
    "KINETIC_MODELS",
    "LIMITERS",
    "TEMPLATES",
    "conservation_report",
    "conservative",
    "convergence_study",
    "error_norms",
    "exact_riemann",
    "exit_thrust",
    "get_preset",
    "mixture_gamma",
    "physical_state",
    "preset_names",
    "preset_primitive",
    "primitive",
    "react",
    "riemann_errors",
    "riemann_reference",
    "temperature",
    "template_primitive",
]

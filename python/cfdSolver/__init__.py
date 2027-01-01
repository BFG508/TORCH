"""TORCH reactive finite-volume CFD package.

Finite-volume Euler solver for inert and reduced reactive gas dynamics
in 1D, 2D and 3D on Cartesian, cylindrical, annular and spherical grids,
with conservative adaptive meshes, restartable HDF5 checkpoints and
VTK/XDMF output. The MATLAB and Rust implementations have the same
features and read and write the same files.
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
from .torchChemistry import (
    get_mixture,
    make_chemistry,
    mixture_gamma,
    mixture_names,
)
from .torchDetonation import (
    chapman_jouguet,
    detonation_report,
    znd_profile,
)
from .torchPhysics import (
    FLUXES,
    KINETIC_MODELS,
    LIMITERS,
    conservative,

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
    "chapman_jouguet",
    "conservation_report",
    "conservative",
    "convergence_study",
    "detonation_report",
    "error_norms",
    "exact_riemann",
    "exit_thrust",
    "get_mixture",
    "get_preset",
    "make_chemistry",
    "mixture_gamma",
    "mixture_names",
    "physical_state",
    "preset_names",
    "preset_primitive",
    "primitive",
    "react",
    "riemann_errors",
    "riemann_reference",
    "temperature",
    "template_primitive",
    "znd_profile",
]

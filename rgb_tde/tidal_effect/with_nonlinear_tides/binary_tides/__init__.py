"""Public API for Newtonian binary stars with dynamical tides.

Start with examples/bound_binary.py, then read system.py for the equations.
"""

from .star import Star
from .system import BinarySystem
from .result import Simulation
from .tensors import BASIS
from .nonlinear import NonlinearCouplings
from .units import (
    G_SI,
    MSUN_SI,
    RSUN_SI,
    TIME_SI,
    VELOCITY_SI,
    ENERGY_SI,
    ANGULAR_MOMENTUM_SI,
)

# Compatibility with scripts written for the original single-file version.
BinaryTideCalculator = BinarySystem

__all__ = [
    "Star",
    "BinarySystem",
    "BinaryTideCalculator",
    "Simulation",
    "BASIS",
    "NonlinearCouplings",
    "G_SI",
    "MSUN_SI",
    "RSUN_SI",
    "TIME_SI",
    "VELOCITY_SI",
    "ENERGY_SI",
    "ANGULAR_MOMENTUM_SI",
]

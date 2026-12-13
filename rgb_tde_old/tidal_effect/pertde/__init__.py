r"""``pertde`` -- a perturbative model for tidal disruption events.

A rewrite of the model of Zhou, Tomaselli, Martinez-Rodriguez & Li
(arXiv:2504.16025) and its relativistic extension, built to be verifiable rather
than merely runnable.

Reading order
-------------

1. :mod:`pertde.units`      -- unit systems and every conversion between them
2. :mod:`pertde.star`       -- stellar structure, modes, overlap integrals
3. :mod:`pertde.types`      -- the objects that flow between stages
4. :mod:`pertde.backends`   -- orbit and tidal field: Newtonian or Kerr
5. :mod:`pertde.response`   -- the effective theory (shared by both backends)
6. :mod:`pertde.disruption` -- the criterion, and ``NoDisruption``

The organising idea
-------------------
The effective theory of the star is *identical* whether the black hole is
Newtonian or Kerr. Only three things differ: the trajectory, the tidal tensor,
and how debris is propagated afterwards. That is why :mod:`pertde.response` is
written once and the rest is a backend.

Units
-----
Black hole units internally: :math:`G=c=M_{\rm BH}=1`, so ``Rp=6.2`` and
``a=0.99`` mean what the relativistic literature means by them. Stellar-unit
helpers live in :mod:`pertde.units`; never convert by hand.
"""

from .disruption import Disruption, NoDisruption, find_disruption, threshold_energy
from .response import (
    causal_weights,
    greens_function,
    love_number,
    mode_amplitudes,
    quadrupole,
    tidal_energy,
    tidal_energy_parts,
)
from .star import Star, gamma_of_mass, load_gamma_table
from .types import COMPONENTS, OrbitSolution, TidalField
from .units import (
    CONSTANTS_PERTDE_LEGACY,
    CONSTANTS_SELF_CONSISTENT,
    Constants,
    UnitSystem,
)

__all__ = [
    "Star", "gamma_of_mass", "load_gamma_table",
    "UnitSystem", "Constants",
    "CONSTANTS_SELF_CONSISTENT", "CONSTANTS_PERTDE_LEGACY",
    "OrbitSolution", "TidalField", "COMPONENTS",
    "greens_function", "love_number", "quadrupole", "mode_amplitudes",
    "tidal_energy", "tidal_energy_parts", "causal_weights",
    "Disruption", "NoDisruption", "find_disruption", "threshold_energy",
]

__version__ = "0.1.0.dev0"

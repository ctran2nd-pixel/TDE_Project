r"""``bintides`` -- two stars with conservative linear dynamical tides.

A rewrite of an earlier binary-star code (``Binary-tides-readable``, whose
results are frozen in ``goldens/binary/``), built to the standard of
:mod:`pertde`, whose stellar models and overlap integrals it shares. The physics
and its derivation are in ``bintides/THEORY.md``.

Reading order
-------------

1. :mod:`bintides.units`       -- code units and every conversion out of them
2. :mod:`bintides.stf`         -- five-component STF tensors and the tidal field
3. :mod:`bintides.bodies`      -- stars as tidal bodies, and the :class:`Binary`
4. :mod:`bintides.types`       -- state layout, trajectory, typed outcomes
5. :mod:`bintides.system`      -- the equations of motion (the physics core)
6. :mod:`bintides.initial`     -- ellipse, encounter, circular orbit
7. :mod:`bintides.evolve`      -- integrate and sample
8. :mod:`bintides.diagnostics` -- energies, angular momenta, shapes, conservation
9. :mod:`bintides.capture`     -- first-passage capture of an encounter
10. :mod:`bintides.density`    -- displacement and density inside a deformed star
11. :mod:`bintides.io`         -- save and load a trajectory
12. :mod:`bintides.scan`       -- the example recipes; checkpointed scans (not
    imported here, as :mod:`pertde.scan` is not)

The organising idea
-------------------
The star is pertde's effective theory -- the same :math:`\ell=2` modes, the same
overlap integrals :math:`N_n, D_n`, the same sign of the tidal tensor. What is
new is that both stars are deformable and the orbit is not prescribed: one
Hamiltonian (:mod:`bintides.system`) gives both the mode forcing and the
backreaction on the orbit, so energy and angular momentum move between orbit
and stars with conserved totals, and pertde's convolution becomes an ODE.
``Binary(..., backreaction=False)`` drops the backreaction: that is pertde's
prescribed-orbit limit, in which the mode energy equals pertde's :math:`E_Q`
(``tests/test_binary_pertde_limit.py``).

Units
-----
:math:`G=M_\odot=R_\odot=1` internally, with the original binary code's
constants (not pertde's); arrays put time on the last axis, as in pertde.
Never convert by hand: :mod:`bintides.units` has every conversion.
"""

# ``evolve`` (the function) is not re-exported: it would shadow the submodule
# ``bintides.evolve``. Use ``from bintides.evolve import evolve``.
from .bodies import (MODE_KINDS, Binary, TidalBody, available_stars, default_star_dir,
                     load_star, mode_set)
from .capture import CaptureResult, classify
from .density import density_map, radial_profiles, surface_contour
from .diagnostics import (
    angular_momenta,
    apsidal_advance,
    conservation,
    energies,
    energy_rates,
    observables,
    osculating_elements,
    run_summary,
)
from .initial import circular, eccentric, encounter, from_position_velocity, kepler_period
from .io import load, save
from .stf import (
    BASIS,
    field_components,
    field_rate_components,
    tidal_tensor,
    to_components,
    to_tensor,
)
from .system import acceleration, mode_force, rhs, static_potential, static_response
from .types import Events, IntegrationError, NoCircularOrbit, StateLayout, Trajectory
from .units import CONSTANTS_DEFAULT, CodeUnits, Constants

__all__ = [
    "CodeUnits", "Constants", "CONSTANTS_DEFAULT",
    "BASIS", "to_tensor", "to_components", "field_components", "field_rate_components",
    "tidal_tensor",
    "TidalBody", "Binary", "load_star", "available_stars", "default_star_dir", "MODE_KINDS", "mode_set",
    "StateLayout", "Events", "Trajectory", "NoCircularOrbit", "IntegrationError",
    "acceleration", "mode_force", "rhs", "static_response", "static_potential",
    "from_position_velocity", "eccentric", "encounter", "circular", "kepler_period",
    "energies", "energy_rates", "angular_momenta", "osculating_elements", "apsidal_advance",
    "observables", "conservation", "run_summary",
    "CaptureResult", "classify",
    "radial_profiles", "density_map", "surface_contour",
    "save", "load",
]

__version__ = "0.1.0.dev0"

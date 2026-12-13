r"""Interchangeable orbit / tidal-field / debris backends.

The physics of this model separates cleanly. The effective theory of the star --
the mode spectrum, the overlap integrals, the retarded Green's function, the
disruption criterion -- is *identical* whether the black hole is Newtonian or
Kerr. Only three things differ:

1. the centre-of-mass trajectory,
2. the tidal tensor in the star's local frame,
3. how a displaced fluid element's orbit is propagated afterwards.

The published code expresses this as pairs of parallel methods on one class
(``_compute_orbit`` / ``_compute_rel_orbit``, and so on). Here it is expressed
as a backend, so that the shared layer is written once and adding a case --
inclined Kerr orbits, a post-Newtonian expansion, an alternative metric -- is a
new module rather than another copy of the pipeline.

A backend supplies:

.. code-block:: text

    orbit(Rp, N, *, spin, energy, carter, ...) -> OrbitSolution
    tidal_field(orbit)                         -> TidalField
    debris_propagator(...)                     -> see pertde.debris

Both backends work in black hole units (:math:`G=c=M_{\rm BH}=1`).
"""

from . import kerr, newtonian

__all__ = ["newtonian", "kerr"]

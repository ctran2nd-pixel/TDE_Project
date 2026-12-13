r"""The effective theory of the star: response, tidal energy, Love number.

**This module is shared by every backend and knows about none of them.** It
consumes a :class:`~pertde.types.TidalField` and a :class:`~pertde.star.Star`
and produces the quadrupole and the energy stored in it. That the Newtonian and
Kerr cases need exactly the same code here is the central structural fact of the
model, and making it literal -- rather than two parallel methods -- is the main
architectural change from the published implementation.

The physics
-----------
The star is a point particle carrying a quadrupole,

.. math::
   S = \int\dd\tau\;\Bigl[-M_\star - \tfrac12 Q_{ij}\mathcal E^{ij}
       + \mathcal L_Q(Q_{ij},\dot Q_{ij})\Bigr],

and linear fluid perturbation theory makes :math:`\mathcal L_Q` a sum of
harmonic oscillators -- the stellar normal modes. The retarded solution is a
convolution,

.. math::
   Q_{ij}(\tau) = -\int_{-\infty}^{\tau}
       G_{\rm ret}(\tau-\tau')\,\mathcal E_{ij}(\tau')\,\dd\tau',

with, in black hole units,

.. math::
   G_{\rm ret}(\Delta\tau) = \frac{16\pi}{15}\,q\,\hat R_\star^2
       \sum_n \frac{\mathcal D_n^2}{\mathcal N_n}
       \frac{\sin(\omega_n\Delta\tau)}{\omega_n} .

The prefactor :math:`q\hat R_\star^2` is what the stellar-unit form
(:math:`16\pi/15` alone) turns into once lengths are measured in
:math:`GM_{\rm BH}/c^2`; :func:`~pertde.units.UnitSystem.bh_to_stellar` and the
tests confirm the two agree.

Causality
---------
Discretised, the convolution is a matrix product with a **lower-triangular**
kernel. Dropping the mask produces a smooth, plausible, wrong answer in which
the star deforms before the black hole arrives -- with no error and no warning.
The weights are therefore built in one place, :func:`causal_weights`, and two of
their properties are asserted directly in the test suite.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import integrate

from .star import Star
from .types import COMPONENTS, TidalField
from .units import UnitSystem

#: The angular factor from the :math:`\ell=2` overlap integrals.
QUADRUPOLE_PREFACTOR = 16.0 * np.pi / 15.0


def mode_frequencies(star: Star, units: UnitSystem, kind: str = "all") -> np.ndarray:
    r"""Eigenfrequencies in black hole units.

    ``GYRE`` reports :math:`\omega` in :math:`\sqrt{GM_\star/R_\star^3}`, so this
    is one call to :meth:`~pertde.units.UnitSystem.gyre_omega_to_bh`. Doing it
    here, once, is why no other module contains a stray
    ``np.sqrt(mass_ratio / Rstar**3)``.
    """
    return units.gyre_omega_to_bh(star.omega[star.mode_indices(kind)])


def causal_weights(tau: np.ndarray) -> np.ndarray:
    r"""Lower-triangular trapezoidal quadrature weights :math:`w_{ij}`.

    Row :math:`i` integrates from :math:`\tau_0` to :math:`\tau_i`, so that

    .. math:: \int_{\tau_0}^{\tau_i} f(\tau')\,\dd\tau'
              \simeq \sum_j w_{ij} f(\tau_j) .

    Two properties make this testable, and both are asserted:
    the strict upper triangle vanishes (causality), and each row sums to
    :math:`\tau_i-\tau_0` (correct normalisation).
    """
    tau = np.asarray(tau, dtype=float)
    d = np.diff(tau)
    if not np.allclose(d, d[0], rtol=1e-10):
        raise ValueError("causal_weights requires a uniform grid")
    dt = float(d[0])

    n = len(tau)
    j = np.arange(n)
    w = np.where(j[None, :] <= j[:, None], dt, 0.0)
    w[:, 0] *= 0.5                       # left endpoint of every row
    w[j, j] *= 0.5                       # right endpoint of every row
    w[0, 0] = 0.0                        # row 0 integrates over zero length
    return w


def greens_function(star: Star, units: UnitSystem,
                    kind: str = "all") -> Callable[[np.ndarray], np.ndarray]:
    r"""Return the retarded quadrupole Green's function in black hole units.

    Parameters
    ----------
    kind
        Restrict the mode sum to ``'all'``, ``'g'``, ``'f'`` or ``'p'``.
        Worth splitting: for the 1 solar-mass model the g modes carry 78% of the
        *static* response and 50% of the energy actually deposited by a fast
        encounter, so "the f mode dominates" is true only of the peak coupling
        per mode, not of the totals.
    """
    idx = star.mode_indices(kind)
    omega = units.gyre_omega_to_bh(star.omega[idx])
    ratio = star.overlap_ratio()[idx]
    prefactor = QUADRUPOLE_PREFACTOR * units.mass_ratio * units.R_star_bh**2

    def G(dtau: np.ndarray) -> np.ndarray:
        dtau = np.asarray(dtau, dtype=float)
        phase = np.sin(omega[:, None] * dtau.reshape(1, -1))
        return (prefactor * (ratio / omega)[:, None] * phase).sum(axis=0).reshape(dtau.shape)

    return G


def love_number(star: Star, *, kind: str = "all") -> float:
    r"""Static quadrupolar response :math:`\lambda=\int_0^\infty G_{\rm ret}\,\dd\Delta\tau`.

    .. math:: \lambda = \frac{16\pi}{15}
              \sum_n \frac{\mathcal D_n^2}{\mathcal N_n\,\omega_n^2}

    in **stellar units**, where the dimensionless Love number is
    :math:`k_2=\tfrac32\lambda`. Returned in stellar units regardless of
    ``units``, because that is the form tabulated in the literature: an
    :math:`n=3` polytrope, a reasonable proxy for a solar-type star, has
    :math:`k_2\simeq0.0144`.

    Comparing against that number is the single best check on the stellar input,
    because it exercises the density weighting, the factors
    :math:`\ell(\ell+1)` and :math:`\ell+1`, and the mode sum all at once,
    against an answer computed by somebody else in the 1930s.

    The static limit is not separate physics: it is the :math:`\omega\to0` limit
    of this same Green's function.
    """
    idx = star.mode_indices(kind)
    return float(QUADRUPOLE_PREFACTOR
                 * np.sum(star.overlap_ratio()[idx] / star.omega[idx] ** 2))


def quadrupole(star: Star, units: UnitSystem, field: TidalField,
               kind: str = "all") -> np.ndarray:
    r"""Convolve the tidal field with the retarded Green's function.

    Returns
    -------
    Q : ndarray, shape (3, 3, N)
        The quadrupole moment in black hole units.

    Notes
    -----
    One matrix product per independent tensor component. Written as a double
    Python loop -- as the relativistic fork of the published code still does --
    this is the slowest step in the calculation; as a matmul it is essentially
    free, which is what makes parameter scans practical.
    """
    tau = field.orbit.tau
    G = greens_function(star, units, kind)
    lag = tau[:, None] - tau[None, :]
    kernel = np.where(lag >= 0.0, G(lag), 0.0) * causal_weights(tau)

    Q = np.zeros_like(field.E)
    for a, b in COMPONENTS:
        val = -kernel @ field.E[a, b]
        Q[a, b] = val
        Q[b, a] = val
    return Q


def mode_amplitudes(star: Star, units: UnitSystem, field: TidalField,
                    at_tau: float | None = None) -> np.ndarray:
    r"""Per-mode amplitudes :math:`q^{(n)}_{ij}`.

    Each mode obeys the same convolution with its own kernel

    .. math:: G_n(\Delta\tau) = \frac{\mathcal D_n}{\mathcal N_n}
              \frac{\sin(\omega_n\Delta\tau)}{\omega_n},

    one power of :math:`\mathcal D` fewer than in :func:`quadrupole`, precisely
    so that the reconstructed displacement
    :math:`\sum_n q^{(n)}\xi^{(n)}` is invariant under ``GYRE``'s arbitrary
    eigenfunction normalisation.

    Parameters
    ----------
    at_tau
        If given, return the amplitudes only at this time, shape
        ``(n_modes, 3, 3)``. Stage two needs them only at the disruption moment,
        and returning the full history costs ``n_modes x 9 x N`` floats for
        nothing -- a few hundred megabytes at production resolution, which is
        what the published code stores.

    Returns
    -------
    ndarray
        Shape ``(n_modes, 3, 3, N)``, or ``(n_modes, 3, 3)`` if ``at_tau`` is set.
    """
    tau = field.orbit.tau
    n = len(tau)
    weights = causal_weights(tau)
    lag = tau[:, None] - tau[None, :]
    causal = lag >= 0.0
    omega = units.gyre_omega_to_bh(star.omega)

    q = np.zeros((star.n_modes, 3, 3, n))
    for m in range(star.n_modes):
        g = (star.overlap[m] / star.norm[m]) * np.sin(omega[m] * lag) / omega[m]
        kernel = np.where(causal, g, 0.0) * weights
        for a, b in COMPONENTS:
            val = -kernel @ field.E[a, b]
            q[m, a, b] = val
            q[m, b, a] = val

    if at_tau is None:
        return q
    # MUST be zeros, not empty. COMPONENTS covers only the four independent
    # entries of a symmetric tensor for an equatorial orbit; the xz and yz
    # components are identically zero and are therefore never assigned. With
    # np.empty they would keep whatever was in that memory -- which is exactly
    # what happened during development: uninitialised values leaked into the
    # displacement field, giving debris positions of thousands of stellar radii
    # and results that changed from run to run with no error anywhere.
    out = np.zeros((star.n_modes, 3, 3))
    for m in range(star.n_modes):
        for a, b in COMPONENTS:
            v = float(np.interp(at_tau, tau, q[m, a, b]))
            out[m, a, b] = v
            out[m, b, a] = v
    return out


def tidal_energy(field: TidalField, Q: np.ndarray) -> np.ndarray:
    r"""Cumulative tidal energy :math:`E_Q(\tau)` stored in the star.

    Starting from the work done by the field on the quadrupole,

    .. math:: E_Q = -\frac12\int_{-\infty}^{\tau}
              \dot Q_{ij}\,\mathcal E^{ij}\,\dd\tau',

    integrate by parts to move the derivative onto the field, which every
    backend supplies analytically, rather than onto the numerically obtained
    :math:`Q`:

    .. math:: E_Q = \frac12\int_{-\infty}^{\tau} Q_{ij}\dot{\mathcal E}^{ij}\dd\tau'
              \;-\;\frac12 Q_{ij}\mathcal E^{ij}\Big|_\tau .

    The boundary term at :math:`\tau\to-\infty` vanishes because the star starts
    unperturbed. The surviving pieces mean different things: the integral
    accumulates the energy irreversibly locked into ringing modes, while
    :math:`-\tfrac12 Q\mathcal E` is the reversible elastic deformation, borrowed
    from the orbit and returned as the star recedes.
    """
    E, dEdt = field.E, field.dEdt
    power = (Q[0, 0] * dEdt[0, 0] + Q[1, 1] * dEdt[1, 1]
             + Q[2, 2] * dEdt[2, 2] + 2.0 * Q[0, 1] * dEdt[0, 1])
    instantaneous = 0.5 * (Q[0, 0] * E[0, 0] + Q[1, 1] * E[1, 1]
                           + Q[2, 2] * E[2, 2] + 2.0 * Q[0, 1] * E[0, 1])
    cumulative = 0.5 * integrate.cumulative_trapezoid(
        power, field.orbit.tau, initial=0.0)
    return cumulative - instantaneous


def tidal_energy_parts(field: TidalField, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the (irreversible, reversible) contributions to :func:`tidal_energy` separately.

    Plotting them apart makes the adiabatic/impulsive distinction visible: the
    reversible piece is a transient that returns to zero, the irreversible piece
    plateaus at whatever the modes kept.
    """
    E, dEdt = field.E, field.dEdt
    power = (Q[0, 0] * dEdt[0, 0] + Q[1, 1] * dEdt[1, 1]
             + Q[2, 2] * dEdt[2, 2] + 2.0 * Q[0, 1] * dEdt[0, 1])
    irreversible = 0.5 * integrate.cumulative_trapezoid(
        power, field.orbit.tau, initial=0.0)
    reversible = -0.5 * (Q[0, 0] * E[0, 0] + Q[1, 1] * E[1, 1]
                         + Q[2, 2] * E[2, 2] + 2.0 * Q[0, 1] * E[0, 1])
    return irreversible, reversible

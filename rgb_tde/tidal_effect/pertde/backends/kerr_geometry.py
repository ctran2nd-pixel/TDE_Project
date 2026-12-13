r"""Local Kerr geometry at a point: metric, connection, tetrad, null vectors.

Everything here is a **pure function returning an array**. The published code
instead has methods that assign their result to their own name
(``self.l_null = lalpha`` inside ``def l_null``), so after one call the method
*is* an array and the object can never be sampled again. Returning values costs
nothing and removes that failure mode entirely.

Index conventions, stated once and used everywhere
--------------------------------------------------
* Coordinates are Boyer--Lindquist, :math:`\mu\in(t,r,\theta,\phi)=(0,1,2,3)`.
* ``metric[b, g]`` is :math:`g_{\beta\gamma}`.
* ``christoffel[a, g, m]`` is :math:`\Gamma^{\alpha}{}_{\gamma\mu}` -- the
  **first** index is the upper one.
* ``tetrad[mu, A]`` is :math:`\lambda^{\mu}{}_{A}`, with ``A=0`` the four-velocity
  of the stellar centre and ``A=1,2,3`` the spatial legs.
* For an equatorial orbit, leg ``3`` points along :math:`\theta`, i.e. normal to
  the orbital plane, while legs ``1`` and ``2`` span it. The local Cartesian
  labels are therefore ``(x, y, z) = (1, 2, 3)``.

That last line is worth stating explicitly because the accompanying paper draft
uses Marck's ordering, ``(x, y, z) = (1, 3, 2)``, for a differently constructed
tetrad. The two are different conventions for the same geometry; mixing them
swaps an in-plane direction with the normal, which is a mistake that produces
plausible, wrong debris distributions. The convention here is the one the
published implementation actually uses, and
``tests/test_debris.py::test_third_leg_is_normal_to_the_orbit`` pins it.
"""

from __future__ import annotations

import numpy as np


def metric(r: float, spin: float, theta: float = np.pi / 2) -> np.ndarray:
    r"""Kerr metric :math:`g_{\beta\gamma}` in Boyer--Lindquist coordinates."""
    a = spin
    s, c = np.sin(theta), np.cos(theta)
    delta = r**2 + a**2 - 2.0 * r
    sigma = r**2 + a**2 * c**2
    A = (r**2 + a**2) ** 2 - delta * a**2 * s**2

    g = np.zeros((4, 4))
    g[0, 0] = -(1.0 - 2.0 * r / sigma)
    g[1, 1] = sigma / delta
    g[2, 2] = sigma
    g[3, 3] = (A / sigma) * s**2
    g[0, 3] = g[3, 0] = -(2.0 * a * r * s**2) / sigma
    return g


def christoffel(r: float, spin: float, theta: float = np.pi / 2) -> np.ndarray:
    r"""Christoffel symbols :math:`\Gamma^{\alpha}{}_{\gamma\mu}`, shape ``(4,4,4)``.

    Note that ``theta`` is honoured. The published version accepts the argument
    and then overwrites it with :math:`\pi/2` on its second line, so passing any
    other value silently returns the equatorial answer.
    """
    a = spin
    s, c = np.sin(theta), np.cos(theta)
    delta = r**2 + a**2 - 2.0 * r
    sigma = r**2 + a**2 * c**2
    A = (r**2 + a**2) ** 2 - delta * a**2 * s**2

    C = np.zeros((4, 4, 4))
    C[1, 0, 0] = (delta / sigma**3) * (2.0 * r**2 - sigma)
    C[2, 0, 0] = -(2.0 * a**2 * r * s * c) / sigma**3

    C[1, 1, 1] = (r / sigma) - ((r - 1.0) / delta)
    C[2, 1, 1] = (a**2 * s * c) / (sigma * delta)

    C[1, 2, 2] = -(r * delta) / sigma
    C[2, 2, 2] = -(a**2 * s * c) / sigma

    C[1, 3, 3] = -((delta * s**2) / sigma) * (
        r - ((a**2 * s**2) / sigma**2) * (2.0 * r**2 - sigma))
    C[2, 3, 3] = -((s * c) / sigma**3) * (
        (r**2 + a**2) * A - sigma * delta * a**2 * s**2)

    C[0, 0, 1] = C[0, 1, 0] = ((r**2 + a**2) / (sigma**2 * delta)) * (2.0 * r**2 - sigma)
    C[3, 0, 1] = C[3, 1, 0] = (a / (sigma**2 * delta)) * (2.0 * r**2 - sigma)

    C[0, 0, 2] = C[0, 2, 0] = -(2.0 * a**2 * r * s * c) / sigma**2
    C[3, 0, 2] = C[3, 2, 0] = -(2.0 * a * r * c) / (sigma**2 * s)

    C[1, 0, 3] = C[1, 3, 0] = -((a * delta * s**2) / sigma**3) * (2.0 * r**2 - sigma)
    C[2, 0, 3] = C[2, 3, 0] = (2.0 * a * r * (r**2 + a**2) * s * c) / sigma**3

    C[1, 1, 2] = C[1, 2, 1] = -(a**2 * s * c) / sigma
    C[2, 1, 2] = C[2, 2, 1] = r / sigma

    C[0, 1, 3] = C[0, 3, 1] = -((a * s**2) / (sigma * delta)) * (
        ((2.0 * r**2) / sigma) * (r**2 + a**2) + r**2 - a**2)
    C[3, 1, 3] = C[3, 3, 1] = (r / sigma) - (
        ((a**2 * s**2) / (sigma * delta)) * (r - 1.0 + ((2.0 * r**2) / sigma)))

    C[0, 2, 3] = C[0, 3, 2] = (2.0 * a**3 * r * s**3 * c) / sigma**2
    C[3, 2, 3] = C[3, 3, 2] = (c / s) * (1.0 + ((2.0 * a**2 * r * s**2) / sigma**2))
    return C


def tetrad(r: float, spin: float, Lz: float, tdot: float, rdot: float,
           phidot: float, carter: float = 0.0,
           theta: float = np.pi / 2, thetadot: float = 0.0,
           energy: float = 1.0) -> np.ndarray:
    r"""Orthonormal tetrad :math:`\lambda^{\mu}{}_{A}` at a point on the orbit.

    Column 0 is the four-velocity; columns 1--3 are the spatial legs, with leg 3
    normal to the orbital plane in the equatorial case.

    Notes
    -----
    Written with :math:`\mathcal K = \mathcal Q + (L_z - aE)^2` carrying its
    :math:`E`. The published version hard-codes :math:`(L_z-a)^2`, which is
    correct only at :math:`E=1` and is one of the places where its unused ``E``
    parameter quietly fails.
    """
    a = spin
    s, c = np.sin(theta), np.cos(theta)
    K = carter + (Lz - a * energy) ** 2
    sigma = r**2 + a**2 * c**2
    delta = r**2 + a**2 - 2.0 * r

    alpha = np.sqrt((K - a**2 * c**2) / (r**2 + K))
    beta = 1.0 / alpha
    sqrtK = np.sqrt(K)

    L = np.zeros((4, 4))
    L[0, 0], L[1, 0], L[2, 0], L[3, 0] = tdot, rdot, thetadot, phidot

    L[0, 1] = (1.0 / sqrtK) * ((alpha * (r**2 + a**2) * r * rdot) / delta
                               + beta * a**2 * s * c * thetadot)
    L[1, 1] = ((alpha * r) / (sigma * sqrtK)) * ((r**2 + a**2) - a * Lz)
    L[2, 1] = ((beta * a * c) / (sigma * sqrtK)) * (a * s - (Lz / s))
    L[3, 1] = (a / sqrtK) * ((alpha * r * rdot) / delta + (beta * c * thetadot) / s)

    L[0, 2] = (alpha * ((r**2 + a**2) / (sigma * delta)) * ((r**2 + a**2) - a * Lz)
               - beta * (a / sigma) * (a * s**2 - Lz))
    L[1, 2] = alpha * rdot
    L[2, 2] = beta * thetadot
    L[3, 2] = ((alpha * a) / (sigma * delta)) * ((r**2 + a**2) - a * Lz) \
        - (beta / sigma) * (a - (Lz / s**2))

    L[0, 3] = (a / sqrtK) * (((r**2 + a**2) * c * rdot) / delta - r * s * thetadot)
    L[1, 3] = ((a * c) / (sigma * sqrtK)) * ((r**2 + a**2) - a * Lz)
    L[2, 3] = -(r / (sigma * sqrtK)) * (a * s - (Lz / s))
    L[3, 3] = (1.0 / sqrtK) * ((a**2 * c * rdot) / delta - (r * thetadot) / s)
    return L


def principal_null_vectors(r: float, spin: float,
                           theta: float = np.pi / 2) -> tuple[np.ndarray, np.ndarray]:
    r"""The two principal null directions :math:`l^\alpha` and :math:`n^\alpha`.

    These are the directions in which the Weyl tensor of a Kerr spacetime takes
    its simplest (type D) form; they define the Killing tensor and therefore the
    Carter constant, which is why they appear in :math:`\delta\mathcal K`.
    """
    a = spin
    sigma = r**2 + a**2 * np.cos(theta) ** 2
    delta = r**2 + a**2 - 2.0 * r

    l = np.array([(r**2 + a**2) / delta, 1.0, 0.0, a / delta])
    n = np.array([(r**2 + a**2) / (2.0 * sigma), -delta / (2.0 * sigma),
                  0.0, a / (2.0 * sigma)])
    return l, n


def d_sigma_ln(r: float, spin: float) -> np.ndarray:
    r"""Coordinate derivatives :math:`\partial_\gamma T^{\alpha\beta}` of :math:`T=\Sigma\,l\otimes n`.

    Shape ``(4, 4, 4)`` indexed ``[gamma, alpha, beta]``. Only the
    :math:`\gamma=r` slice is non-zero on an equatorial orbit, because every
    component depends on :math:`r` alone once :math:`\theta` is fixed.
    """
    a = spin
    delta = r**2 + a**2 - 2.0 * r
    table = np.zeros((4, 4, 4))

    table[1, 0, 0] = (-(((-2.0 + 2.0 * r) * (a**2 + r**2) ** 2) / (2.0 * delta**2))
                      + (2.0 * r * (a**2 + r**2)) / delta)
    table[1, 0, 1] = -r
    table[1, 0, 3] = table[1, 3, 0] = (
        -(a * ((-2.0 + 2.0 * r) * (a**2 + r**2)) / (2.0 * delta**2))
        + (a * r) / delta)
    table[1, 1, 0] = r
    table[1, 1, 1] = 0.5 * (2.0 - 2.0 * r)
    table[1, 3, 3] = -((a**2 * (2.0 * r - 2.0)) / (2.0 * delta**2))
    return table


def check_tetrad(L: np.ndarray, g: np.ndarray, atol: float = 1e-8) -> float:
    r"""Return the largest violation of :math:`g_{\mu\nu}\lambda^\mu_A\lambda^\nu_B=\eta_{AB}`.

    Orthonormality is a free, complete check on the tetrad: it fails if any
    component is wrong. The published code never performs it.
    """
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    got = np.einsum("mn,ma,nb->ab", g, L, L)
    return float(np.max(np.abs(got - eta)))

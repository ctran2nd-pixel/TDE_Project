r"""The quadrupole of the displaced star, to second order in the amplitudes.

The mass quadrupole :math:`Q_{ij}=\int\rho_0\,(x+\xi)_{\langle i}(x+\xi)_{j\rangle}d^3x`
is exactly quadratic in :math:`\boldsymbol\xi`. Its linear part is
:math:`\sum_nc_nU_n` (Part I); its quadratic part (THEORY.md II.4) is

.. math:: Q_2=\sum_{nm}\beta_{nm}\,{\rm STF}(U_nU_m),\qquad
          \beta_{nm}=\frac17\int_0^R\rho_0r^2\big[4f_nf_m+6(f_nh_m+h_nf_m)+30h_nh_m\big]dr.

:func:`quadrupole_direct` evaluates the definition by quadrature, for the tests.
"""

from __future__ import annotations

import numpy as np

from ..stf import BASIS
from .angular import harmonics, sphere_quadrature
from .radial import RadialData


def beta(data: RadialData) -> np.ndarray:
    r""":math:`\beta_{nm}` (symmetric, dimensionless in code units)."""
    w = data.w * data.rho
    f, h = data.f, data.h
    fh = np.einsum("r,nr,mr->nm", w, f, h)
    return (4 * np.einsum("r,nr,mr->nm", w, f, f) + 6 * (fh + fh.T) + 30 * np.einsum("r,nr,mr->nm", w, h, h)) / 7


def quadrupole_direct(data: RadialData, u: np.ndarray, degree: int = 12) -> np.ndarray:
    r"""STF components :math:`B_a:\int\rho_0[(x+\xi)(x+\xi)]` minus the background, for amplitudes ``u`` (N, 5)."""
    q = sphere_quadrature(degree)
    Y, G = harmonics(q.n)                                       # (5, K), (5, K, 3)
    n = q.n.T                                                   # (K, 3)
    xi = (np.einsum("na,nr,ak,ki->rki", u, data.f, Y, n)
          + np.einsum("na,nr,aki->rki", u, data.h, G))          # (n_r, K, 3)
    x = data.r[:, None, None] * n[None]
    full = np.einsum("rki,rkj->rkij", x + xi, x + xi) - np.einsum("rki,rkj->rkij", x, x)
    Q = np.einsum("rkij,r,k->ij", full, data.w * data.rho, q.w)
    return np.einsum("aij,ij->a", BASIS, Q)

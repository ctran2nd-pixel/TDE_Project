r"""Radial period of a bound Kerr geodesic, for large batches of debris.

The fallback time of a fluid element is the coordinate-time radial period of its
perturbed geodesic,

.. math::
   T_r = 2\int_{r_2}^{r_1}\frac{(r^2+a^2)P(r)}{\Delta\sqrt{\mathcal R(r)}}\,\dd r
         + \bigl(aL_z - a^2E\bigr)\,\Lambda_r ,
   \qquad
   \Lambda_r = 2\int_{r_2}^{r_1}\frac{\dd r}{\sqrt{\mathcal R(r)}} ,

where :math:`r_1>r_2>r_3>r_4` are the roots of the quartic radial potential and
:math:`r_1,r_2` are apocentre and pericentre.

Two things make this numerically delicate, and both are handled here rather than
worked around.

**The integrand looks singular and is not.** :math:`\mathcal R` vanishes at both
limits, so :math:`1/\sqrt{\mathcal R}` diverges there. The published code
substitutes :math:`r=\frac{r_1+r_2}{2}+\frac{r_1-r_2}{2}\cos\chi`, evaluates
:math:`\sqrt{\mathcal R(r)}` from the quartic, and clips negative values to zero
to survive round-off near the endpoints. That loses precision exactly where the
integrand is largest. But the substitution cancels the singularity *exactly*:
writing :math:`\mathcal R = c_4(r-r_1)(r-r_2)(r-r_3)(r-r_4)` and using
:math:`r-r_1=-(r_1-r_2)\sin^2\frac\chi2`,
:math:`r-r_2=(r_1-r_2)\cos^2\frac\chi2`,

.. math::
   \sqrt{\mathcal R} = \tfrac12 (r_1-r_2)\,|\sin\chi|\,
                       \sqrt{(1-E^2)(r-r_3)(r-r_4)} ,
   \qquad
   \dd r = -\tfrac12 (r_1-r_2)\sin\chi\,\dd\chi ,

so the :math:`\sin\chi` cancels and

.. math::
   \int_{r_2}^{r_1}\frac{f(r)\,\dd r}{\sqrt{\mathcal R}}
   = \int_0^{\pi}\frac{f(r(\chi))\,\dd\chi}
          {\sqrt{(1-E^2)\,(r-r_3)(r-r_4)}} .

The integrand on the right is smooth and bounded on the whole interval. No
clipping, no endpoint loss.

**Roots of a near-degenerate quartic.** The leading coefficient is
:math:`c_4=E^2-1`, which vanishes for a marginally bound orbit. Debris energies
sit within a per cent of :math:`E=1`, so :math:`c_4` is small and the companion
matrix is formed by dividing by it -- badly conditioned, and worst for the
weakly bound elements that set the late-time tail of the light curve. We keep
the fast batched eigensolve for an initial estimate and then **polish every root
with Newton iterations on the original polynomial**, which restores full accuracy
for a few vectorised operations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipk

#: Gauss--Legendre nodes for the chi integral. 96 is ample: the integrand is
#: analytic on [0, pi] after the substitution above, so convergence is spectral.
N_QUAD_DEFAULT = 96

#: Elements processed per chunk, bounding the temporary ``(chunk, N_QUAD)``
#: arrays. Debris clouds run to millions of elements.
CHUNK_DEFAULT = 50_000


@dataclass(frozen=True)
class RadialPeriods:
    r"""Result of a batched radial-period calculation.

    Attributes
    ----------
    T_r : ndarray
        Coordinate-time radial period, ``nan`` where undefined.
    Lambda_r : ndarray
        Mino-time radial period, ``nan`` where undefined.
    roots : ndarray, shape (n, 4)
        :math:`r_1>r_2>r_3>r_4`, ``nan`` where not all real.
    bound : ndarray of bool
        :math:`E<1`.
    has_turning_point : ndarray of bool
        Four real roots with :math:`r_2` outside the horizon.
    residual : ndarray
        :math:`\max_i|\mathcal R(r_i)|` scaled by the polynomial, after
        polishing. A diagnostic: if this is not tiny, the roots are wrong.
    """

    T_r: np.ndarray
    Lambda_r: np.ndarray
    roots: np.ndarray
    bound: np.ndarray
    has_turning_point: np.ndarray
    residual: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        """Elements with a finite, positive period."""
        return np.isfinite(self.T_r) & (self.T_r > 0)

    def summary(self) -> str:
        n = self.T_r.size
        return "\n".join([
            f"elements          : {n:,}",
            f"bound (E<1)       : {self.bound.sum():,} ({100*self.bound.mean():.2f}%)",
            f"turning point     : {self.has_turning_point.sum():,}",
            f"finite period     : {self.valid.sum():,} ({100*self.valid.mean():.2f}%)",
            f"max root residual : {np.nanmax(self.residual):.2e}",
        ])


# ----------------------------------------------------------------------
def radial_coefficients(spin: float, E: np.ndarray, Lz: np.ndarray,
                        Q: np.ndarray) -> np.ndarray:
    r"""Ascending-order coefficients of :math:`\mathcal R(r)`, shape ``(n, 5)``."""
    a = spin
    kappa = (Lz - a * E) ** 2
    B = E * a**2 - a * Lz
    return np.stack([
        B**2 - a**2 * (kappa + Q),          # c0
        2.0 * (kappa + Q),                  # c1
        2.0 * E * B - kappa - Q - a**2,     # c2
        np.full_like(E, 2.0),               # c3
        E**2 - 1.0,                         # c4
    ], axis=1)


def _polyval(c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Evaluate ascending-order polynomials ``c`` (n, k) at ``r`` (n, ...)."""
    out = np.zeros_like(r)
    for k in range(c.shape[1] - 1, -1, -1):
        out = out * r + c[:, k].reshape((-1,) + (1,) * (r.ndim - 1))
    return out


def _polyder_val(c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Evaluate the derivative of ascending-order polynomials at ``r``."""
    out = np.zeros_like(r)
    for k in range(c.shape[1] - 1, 0, -1):
        out = out * r + k * c[:, k].reshape((-1,) + (1,) * (r.ndim - 1))
    return out


def quartic_roots(coeffs: np.ndarray, n_polish: int = 3) -> tuple[np.ndarray, np.ndarray]:
    r"""Roots of a batch of quartics, sorted descending, with Newton polishing.

    Parameters
    ----------
    coeffs : ndarray, shape (n, 5)
        Ascending-order coefficients; ``coeffs[:, 4]`` may be small but must be
        non-zero (the caller restricts to :math:`E<1`).
    n_polish
        Newton iterations applied to each root against the original polynomial.
        The companion-matrix estimate loses digits when :math:`c_4\to0`; this
        puts them back. Two is normally enough, three is free.

    Returns
    -------
    roots : ndarray, shape (n, 4)
        Real parts, sorted descending. ``nan`` for rows without four real roots.
    residual : ndarray, shape (n,)
        :math:`\max_i |\mathcal R(r_i)| / \max_k |c_k| \max(1,|r_i|)^4`.
    """
    n = coeffs.shape[0]
    roots = np.full((n, 4), np.nan)
    residual = np.full(n, np.nan)
    if n == 0:
        return roots, residual

    c4 = coeffs[:, 4]
    # Companion matrix of the monic polynomial. Scaling each row by the largest
    # coefficient first keeps the eigensolve better conditioned.
    scale = np.max(np.abs(coeffs), axis=1)
    scale[scale == 0.0] = 1.0
    cs = coeffs / scale[:, None]
    c4s = cs[:, 4]

    C = np.zeros((n, 4, 4))
    C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1.0
    C[:, 0, 3] = -cs[:, 0] / c4s
    C[:, 1, 3] = -cs[:, 1] / c4s
    C[:, 2, 3] = -cs[:, 2] / c4s
    C[:, 3, 3] = -cs[:, 3] / c4s

    ev = np.linalg.eigvals(C)

    # Keep rows whose four roots are all (numerically) real.
    span = np.max(np.abs(ev), axis=1)
    span[span == 0.0] = 1.0
    real_enough = np.all(np.abs(ev.imag) <= 1e-6 * span[:, None], axis=1)

    r = np.sort(ev.real, axis=1)[:, ::-1]           # descending

    # --- Newton polish against the ORIGINAL polynomial --------------------
    # This is what the published implementation omits. Near E = 1 the companion
    # matrix is formed by dividing by c4 -> 0 and loses several digits; the
    # weakly bound elements it damages are exactly the ones that set the
    # late-time tail of dM/dT.
    for _ in range(n_polish):
        f = _polyval(coeffs, r)
        fp = _polyder_val(coeffs, r)
        step = np.where(np.abs(fp) > 0.0, f / fp, 0.0)
        # Cap the step so a near-degenerate pair cannot throw a root across the
        # domain; polishing should refine, never relocate.
        cap = 0.1 * np.maximum(np.abs(r), 1.0)
        r = r - np.clip(step, -cap, cap)

    r = np.sort(r, axis=1)[:, ::-1]

    resid = np.abs(_polyval(coeffs, r))
    norm = scale[:, None] * np.maximum(np.abs(r), 1.0) ** 4
    resid = np.max(resid / norm, axis=1)

    roots[real_enough] = r[real_enough]
    residual[real_enough] = resid[real_enough]
    return roots, residual


# ----------------------------------------------------------------------
def _gauss_legendre_chi(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Gauss--Legendre nodes and weights mapped from :math:`[-1,1]` to :math:`[0,\pi]`."""
    x, w = np.polynomial.legendre.leggauss(n_quad)
    return 0.5 * np.pi * (x + 1.0), 0.5 * np.pi * w


def radial_periods(spin: float, E: np.ndarray, Lz: np.ndarray, Q: np.ndarray,
                   n_quad: int = N_QUAD_DEFAULT, chunk: int = CHUNK_DEFAULT,
                   n_polish: int = 3) -> RadialPeriods:
    r"""Coordinate-time radial period for a batch of perturbed geodesics.

    Parameters
    ----------
    spin
        Black hole spin, shared by all elements.
    E, Lz, Q
        Per-element constants of motion, already including their perturbations.
    n_quad, chunk, n_polish
        Quadrature order, elements per chunk, Newton polish iterations.

    Notes
    -----
    Two exclusions, both physical rather than numerical, and both reported
    separately rather than appearing as unexplained ``nan``:

    * :math:`E\ge1` -- unbound, the element escapes;
    * no turning point outside the horizon -- the element plunges and is
      swallowed. This has no Newtonian counterpart and is why a relativistic
      calculation returns a bound fraction below one half.
    """
    E = np.asarray(E, dtype=float).ravel()
    Lz = np.asarray(Lz, dtype=float).ravel()
    Q = np.asarray(Q, dtype=float).ravel()
    n = E.size

    T_r = np.full(n, np.nan)
    Lam = np.full(n, np.nan)
    roots = np.full((n, 4), np.nan)
    residual = np.full(n, np.nan)

    bound = E < 1.0
    has_tp = np.zeros(n, dtype=bool)
    if not bound.any():
        return RadialPeriods(T_r, Lam, roots, bound, has_tp, residual)

    idx = np.flatnonzero(bound)
    coeffs = radial_coefficients(spin, E[idx], Lz[idx], Q[idx])
    rr, res = quartic_roots(coeffs, n_polish=n_polish)
    roots[idx] = rr
    residual[idx] = res

    r_plus = 1.0 + np.sqrt(max(1.0 - spin**2, 0.0))
    ok = np.all(np.isfinite(rr), axis=1) & (rr[:, 1] > r_plus) & (rr[:, 0] > rr[:, 1])
    has_tp[idx] = ok
    if not ok.any():
        return RadialPeriods(T_r, Lam, roots, bound, has_tp, residual)

    sel = idx[ok]
    r1, r2, r3, r4 = (rr[ok, 0], rr[ok, 1], rr[ok, 2], rr[ok, 3])
    Es, Lzs = E[sel], Lz[sel]

    chi, wchi = _gauss_legendre_chi(n_quad)

    lam_out = np.full(sel.size, np.nan)
    tr_out = np.full(sel.size, np.nan)

    for start in range(0, sel.size, chunk):
        sl = slice(start, min(start + chunk, sel.size))
        a1, a2, a3, a4 = r1[sl], r2[sl], r3[sl], r4[sl]
        Ec, Lzc = Es[sl], Lzs[sl]

        mid = 0.5 * (a1 + a2)[:, None]
        half = 0.5 * (a1 - a2)[:, None]
        r = mid + half * np.cos(chi)[None, :]

        # The exact cancellation: sqrt(R) = |sin chi| * (r1-r2)/2 * sqrt(D),
        # with D = (1-E^2)(r-r3)(r-r4), and dr carries the same |sin chi|.
        D = (1.0 - Ec**2)[:, None] * (r - a3[:, None]) * (r - a4[:, None])
        # D > 0 throughout for a valid bound orbit; guard only against round-off
        # at the very endpoints, which the substitution has already regularised.
        inv_sqrtD = 1.0 / np.sqrt(np.maximum(D, np.finfo(float).tiny))

        # Lambda_r comes from the closed form, not from this quadrature.
        # Both are correct, but they converge very differently: for a weakly
        # bound element the apocentre runs to ~10^6 M and the 1/sqrt(D)
        # integrand spans decades, so 96 nodes leave a 2e-3 error in Lambda_r
        # (384 are needed for 1e-12). The T_r integrand carries an extra factor
        # ~r^2 that tames it, and is already converged to 1e-12 at 96 nodes.
        # Those are exactly the long-period elements that set the late-time tail
        # of dM/dT, so the difference matters. The quadrature form is kept in
        # `mino_period_quadrature` as an independent check.
        delta = r**2 - 2.0 * r + spin**2
        P = Ec[:, None] * (r**2 + spin**2) - spin * Lzc[:, None]
        integrand = (r**2 + spin**2) * P / delta
        tr_out[sl] = 2.0 * np.sum(wchi[None, :] * integrand * inv_sqrtD, axis=1)

    lam_out = mino_period_closed_form(Es, rr[ok])

    Lam[sel] = lam_out
    T_r[sel] = tr_out + (spin * Lzs - spin**2 * Es) * lam_out

    good = np.isfinite(T_r) & (T_r > 0)
    T_r[~good] = np.nan
    return RadialPeriods(T_r, Lam, roots, bound, has_tp, residual)


def mino_period_quadrature(E: np.ndarray, roots: np.ndarray,
                           n_quad: int = 384) -> np.ndarray:
    r"""Mino period by Gauss--Legendre quadrature on the regularised integrand.

    An **independent** route to :math:`\Lambda_r`, used to check
    :func:`mino_period_closed_form`: entirely different machinery (Gauss--Legendre
    on :math:`\int_0^\pi \dd\chi/\sqrt{D}` versus Legendre's complete elliptic
    integral), so agreement between them is real evidence rather than a tautology.

    Needs a high node count to converge for weakly bound elements, which is why
    the production path uses the closed form.
    """
    r1, r2, r3, r4 = roots[:, 0], roots[:, 1], roots[:, 2], roots[:, 3]
    chi, wchi = _gauss_legendre_chi(n_quad)
    r = (0.5 * (r1 + r2))[:, None] + (0.5 * (r1 - r2))[:, None] * np.cos(chi)[None, :]
    D = (1.0 - E**2)[:, None] * (r - r3[:, None]) * (r - r4[:, None])
    return 2.0 * np.sum(wchi[None, :] / np.sqrt(np.maximum(D, np.finfo(float).tiny)), axis=1)


def mino_period_closed_form(E: np.ndarray, roots: np.ndarray) -> np.ndarray:
    r"""Closed-form :math:`\Lambda_r` via the complete elliptic integral.

    .. math:: \Lambda_r = \frac{4\,K(k_r^2)}
              {\sqrt{(1-E^2)(r_1-r_3)(r_2-r_4)}},
        \qquad
        k_r^2 = \frac{(r_1-r_2)(r_3-r_4)}{(r_1-r_3)(r_2-r_4)} .

    This is the production path for :math:`\Lambda_r`. It is exact given the
    roots, whereas the quadrature form needs several hundred nodes for weakly
    bound elements; :func:`mino_period_quadrature` provides the independent
    cross-check. See ``tests/test_period.py``.

    Note ``scipy.special.ellipk`` takes the parameter :math:`m=k^2`, not the
    modulus :math:`k`; passing the wrong one is a classic silent error.
    """
    r1, r2, r3, r4 = roots[:, 0], roots[:, 1], roots[:, 2], roots[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))
        denom = np.sqrt((1.0 - E**2) * (r1 - r3) * (r2 - r4))
        out = 4.0 * ellipk(m) / denom
    return np.where(np.isfinite(out) & (out > 0), out, np.nan)

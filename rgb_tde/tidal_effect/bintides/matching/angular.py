r"""Angular factors of the :math:`\ell=2` mode fields, and exact quadrature on the sphere.

For the mode field :math:`\boldsymbol\Psi=f(r)Y\hat{\boldsymbol n}+h(r)\boldsymbol G` with
:math:`Y=c\,\hat n^{\sf T}T\hat n`, :math:`c=\sqrt{15/8\pi}`, :math:`T=B_\alpha` and
:math:`\boldsymbol G=\nabla_\Omega Y=2c\,PT\hat n` (:math:`P=1-\hat n\hat n^{\sf T}`), the
displacement gradient :math:`A_{ij}=\partial_j\Psi_i` is (THEORY.md II.4)

.. math:: A=f'\,M_1+h'\,M_2+\frac fr\,M_3+\frac hr\,M_4,

.. math:: M_1=Y\,\hat n\hat n^{\sf T},\quad M_2=\boldsymbol G\hat n^{\sf T},\quad
          M_3=\hat n\boldsymbol G^{\sf T}+Y\,P,\quad
          M_4=2c\,(PTP-Y_cP)-\hat n\boldsymbol G^{\sf T},\qquad Y_c=\hat n^{\sf T}T\hat n.

(:math:`\partial_j(fY\hat n_i)=f'\hat n_jY\hat n_i+(f/r)(G_j\hat n_i+YP_{ij})` and
:math:`\partial_jG_i=(1/r)[2c\,(TP)_{ij}-2\hat n_iG_j-2cY_cP_{ij}]`, with
:math:`TP=PTP+\hat n\boldsymbol G^{\sf T}/2c`.) The traces give
:math:`\nabla\cdot\boldsymbol\Psi=(f'+2f/r-6h/r)Y`.

Every entry of :math:`M_t` is a polynomial of degree at most four in the
components of :math:`\hat n`, so a product of :math:`k` of them has degree at
most :math:`4k`. :func:`sphere_quadrature` integrates such polynomials exactly
(Gauss--Legendre in :math:`\mu=\cos\theta`, uniform in :math:`\phi`); the
tests check this against a finer rule.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import numpy as np

from ..stf import BASIS

#: :math:`\sqrt{15/8\pi}`: ``Y_alpha = C_Y * n.B_alpha.n`` is unit-normalised on the sphere.
C_Y = np.sqrt(15.0 / (8.0 * np.pi))


@dataclass(frozen=True, eq=False)
class SphereQuadrature:
    """Nodes ``n`` (3, K) and weights ``w`` (K,) on the unit sphere; ``w`` sums to 4 pi."""

    n: np.ndarray
    w: np.ndarray

    @property
    def size(self) -> int:
        return int(self.w.size)


def sphere_quadrature(degree: int) -> SphereQuadrature:
    """A product rule exact for polynomials in the components of n of total degree ``<= degree``."""
    n_mu = degree // 2 + 1                       # Gauss-Legendre: exact to 2 n_mu - 1 in mu
    n_phi = degree + 1                           # trapezoid in phi: exact for |m| <= degree
    mu, wmu = np.polynomial.legendre.leggauss(n_mu)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    st = np.sqrt(1 - mu**2)
    n = np.stack([np.outer(st, np.cos(phi)).ravel(), np.outer(st, np.sin(phi)).ravel(),
                  np.repeat(mu, n_phi)])
    w = np.repeat(wmu, n_phi) * (2 * np.pi / n_phi)
    return SphereQuadrature(n=n, w=w)


def mode_matrices(n: np.ndarray, components=range(5)) -> np.ndarray:
    r"""The angular matrices :math:`M_t` at directions ``n`` (3, K) for STF components ``components``.

    Returns shape ``(4, n_components, K, 3, 3)``: index 0..3 is
    :math:`M_1..M_4` (multiplying :math:`f',h',f/r,h/r`).
    """
    n = np.asarray(n, dtype=float)
    K = n.shape[1]
    nn = np.einsum("ik,jk->kij", n, n)
    P = np.eye(3)[None] - nn
    comps = list(components)
    out = np.empty((4, len(comps), K, 3, 3))
    for c_idx, a in enumerate(comps):
        T = BASIS[a]
        Yc = np.einsum("ik,ij,jk->k", n, T, n)
        Y = C_Y * Yc
        G = 2 * C_Y * np.einsum("kij,jl,lk->ki", P, T, n)          # (K, 3)
        PTP = np.einsum("kij,jl,klm->kim", P, T, P)
        nG = np.einsum("ik,kj->kij", n, G)                          # n G^T
        out[0, c_idx] = Y[:, None, None] * nn
        out[1, c_idx] = np.einsum("ki,jk->kij", G, n)               # G n^T
        out[2, c_idx] = nG + Y[:, None, None] * P
        out[3, c_idx] = 2 * C_Y * (PTP - Yc[:, None, None] * P) - nG
    return out


def harmonics(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Unit-normalised :math:`Y_\alpha` (5, K) and :math:`\boldsymbol G_\alpha=\nabla_\Omega Y_\alpha` (5, K, 3)."""
    n = np.asarray(n, dtype=float)
    Y = C_Y * np.einsum("ik,aij,jk->ak", n, BASIS, n)
    P = np.eye(3)[None] - np.einsum("ik,jk->kij", n, n)
    G = 2 * C_Y * np.einsum("kij,ajl,lk->aki", P, BASIS, n)
    return Y, G


def mode_vectors(n: np.ndarray, components=range(5)) -> np.ndarray:
    r"""The angular vectors of :math:`\boldsymbol\xi/r=(f/r)\,Y\hat{\boldsymbol n}+(h/r)\,\boldsymbol G`.

    Returns shape ``(2, n_components, K, 3)``: index 0 is :math:`Y\hat{\boldsymbol n}`
    (multiplying :math:`f/r`), index 1 is :math:`\boldsymbol G` (multiplying :math:`h/r`).
    """
    n = np.asarray(n, dtype=float)
    Y, G = harmonics(n)
    comps = list(components)
    out = np.empty((2, len(comps), n.shape[1], 3))
    out[0] = Y[comps][:, :, None] * n.T[None]
    out[1] = G[comps]
    return out


# ----------------------------------------------------------------------
# real spherical harmonics and the Cartesian derivatives of psi(r) Y_LM
# ----------------------------------------------------------------------
# Angular functions are polynomials in (n_0, n_1, n_2), stored as dense
# coefficient arrays c[a, b, c] of n_0^a n_1^b n_2^c (trailing three axes).
_PDEG = 10


def _monomial(a: int, b: int, c: int) -> np.ndarray:
    p = np.zeros((_PDEG,) * 3)
    p[a, b, c] = 1.0
    return p


def _times_n(p: np.ndarray, k: int) -> np.ndarray:
    axis = p.ndim - 3 + k
    if np.any(np.take(p, -1, axis=axis)):
        raise OverflowError("polynomial degree exceeds the table size")
    return np.roll(p, 1, axis=axis)


def _diff(p: np.ndarray, k: int) -> np.ndarray:
    axis = p.ndim - 3 + k
    shape = [1] * p.ndim
    shape[axis] = _PDEG
    scaled = p * np.arange(_PDEG).reshape(shape)
    return np.roll(scaled, -1, axis=axis)                         # the wrapped entry is zero


def _tangential_gradient(p: np.ndarray) -> np.ndarray:
    """(P grad_n p)_k = d_k p - n_k (n . grad_n p), stacked on a new leading axis."""
    d = [_diff(p, k) for k in range(3)]
    radial = sum(_times_n(d[l], l) for l in range(3))
    return np.stack([d[k] - _times_n(radial, k) for k in range(3)])


def _poly_eval(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Evaluate coefficient arrays ``p[..., a, b, c]`` at directions ``n`` (3, K) -> (..., K)."""
    pw = np.asarray(n, dtype=float)[:, None, :] ** np.arange(_PDEG)[None, :, None]   # (3, PDEG, K)
    return np.einsum("...abc,ak,bk,ck->...k", p, pw[0], pw[1], pw[2])


@functools.lru_cache(maxsize=None)
def _harmonic_coefficients(L: int) -> np.ndarray:
    """Real orthonormal :math:`Y_{LM}` as coefficient arrays, shape ``(2L+1, PDEG, PDEG, PDEG)``."""
    if L == 0:
        return (_monomial(0, 0, 0) / np.sqrt(4 * np.pi))[None]
    if L == 2:
        out = np.zeros((5,) + (_PDEG,) * 3)
        for a in range(5):
            for i in range(3):
                for j in range(3):
                    e = [0, 0, 0]
                    e[i] += 1
                    e[j] += 1
                    out[a] += C_Y * BASIS[a, i, j] * _monomial(*e)
        return out
    if L != 4:
        raise ValueError(f"harmonics are tabulated for L = 0, 2, 4, not {L}")
    # quartic monomials minus their projection on {1, n_i n_j}, orthonormalised on the sphere
    q = sphere_quadrature(12)
    quartic = [m for m in itertools.product(range(5), repeat=3) if sum(m) == 4]
    lower = [m for m in itertools.product(range(3), repeat=3) if sum(m) in (0, 2)]
    sw = np.sqrt(q.w)
    V4 = np.array([_poly_eval(_monomial(*m), q.n) for m in quartic]).T * sw[:, None]   # (K, 15)
    Vl = np.array([_poly_eval(_monomial(*m), q.n) for m in lower]).T * sw[:, None]     # (K, 7)
    c_low = np.linalg.lstsq(Vl, V4, rcond=None)[0]                                      # (7, 15)
    F = V4 - Vl @ c_low
    _, s, Vt = np.linalg.svd(F, full_matrices=False)
    keep = s > 1e-8 * s[0]
    if keep.sum() != 9:
        raise RuntimeError("the L = 4 harmonic space did not come out nine-dimensional")
    C = Vt[keep].T / s[keep]                                                            # (15, 9)
    P4 = np.array([_monomial(*m) for m in quartic])
    Pl = np.array([_monomial(*m) for m in lower])
    return np.einsum("ik,iabc->kabc", C, P4) - np.einsum("ji,ik,jabc->kabc", c_low, C, Pl)


@functools.lru_cache(maxsize=None)
def _derivative_coefficients(L: int, order: int) -> np.ndarray:
    r"""Coefficient arrays of the :math:`E^{(j)}_{i,M}` of :func:`harmonic_derivatives`."""
    T = [_harmonic_coefficients(L)]                       # j = 0: T[i] has shape (M, *(3,)*j, P, P, P)
    for j in range(order):
        new = []
        for i in range(j + 2):
            acc = 0.0
            if i >= 1:
                acc = acc + np.stack([_times_n(T[i - 1], k) for k in range(3)], axis=1)
            if i <= j:
                acc = acc + (i - j) * np.stack([_times_n(T[i], k) for k in range(3)], axis=1)
                acc = acc + np.moveaxis(_tangential_gradient(T[i]), 0, 1)
            new.append(acc)
        T = new
    return np.stack(T)


def harmonic_derivatives(L: int, order: int, n: np.ndarray) -> np.ndarray:
    r"""Angular tensors of :math:`\nabla^j[\psi(r)Y_{LM}]=\sum_{i\le j}\psi^{(i)}(r)\,r^{i-j}\,E^{(j)}_{i,M}(\hat n)`.

    Returns ``E`` of shape ``(order + 1, 2L + 1, K) + (3,) * order`` for
    ``j = order`` at the directions ``n`` (3, K). The tensors follow from the
    recursion :math:`E^{(j+1)}_i=\hat n\otimes E^{(j)}_{i-1}+(i-j)\,\hat n\otimes
    E^{(j)}_i+\mathsf P\nabla_n\otimes E^{(j)}_i` (new index first), with
    :math:`\mathsf P\nabla_n` the tangential gradient of the polynomial
    extension, starting from :math:`E^{(0)}_0=Y_{LM}`; the polynomial
    algebra is exact. For ``L = 2`` the harmonics are the package's
    :math:`Y_\alpha` (``M`` = STF component); ``L = 4`` uses an orthonormal
    real basis whose choice drops out of every sum over ``M``.
    """
    vals = _poly_eval(_derivative_coefficients(L, order), n)        # (j+1, M, 3..., K)
    return np.moveaxis(vals, -1, 2)

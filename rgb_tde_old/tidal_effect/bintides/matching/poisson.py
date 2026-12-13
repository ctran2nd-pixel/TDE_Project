r"""Self-gravity of the Eulerian density change, by a Galerkin Poisson solve per multipole.

The last term of THEORY.md II.8 is :math:`W[\delta\rho]=-\tfrac G2\iint\delta\rho\,
\delta\rho'/|\boldsymbol x-\boldsymbol x'|`. Mass conservation gives the density
change only through its moments,

.. math:: \int\delta\rho\,\psi\,d^3x=\int\rho_0\,[\psi(\boldsymbol x+\boldsymbol\xi)-\psi(\boldsymbol x)]\,d^3x
          =\sum_{j\ge1}\frac1{j!}\int\rho_0\,\boldsymbol\xi^{\otimes j}\!:\!\nabla^j\psi\,d^3x,

which needs no derivative of the density or of the displacement -- only of the
smooth test function :math:`\psi`. With :math:`\psi=\psi_k(r)Y_{LM}` (B-splines
:math:`\psi_k`) these moments are the Galerkin loads :math:`b^{LM}_k`, and

.. math:: W=-2\pi G\sum_{LM}b^{LM\,\sf T}S_L^{-1}b^{LM},\qquad
          S_{L,kl}=\int_0^R\big[\psi_k'\psi_l'+L(L+1)\psi_k\psi_l/r^2\big]r^2dr+(L+1)R\,\psi_k(R)\psi_l(R)

(the last term is the exterior field, :math:`\Phi\propto r^{-L-1}`). This is the
minimum of :math:`\tfrac1{8\pi G}\int|\nabla\Phi|^2+\int\delta\rho\,\Phi` over the
spline space, so it converges to :math:`W` from above with the square of the
potential's error. Two :math:`\ell=2` fields give :math:`L=0,2,4`; with
:math:`b=b_1+b_2+b_3` (orders in :math:`\boldsymbol\xi`)

.. math:: W_2=-2\pi G\,b_1S^{-1}b_1,\quad W_3=-4\pi G\,b_1S^{-1}b_2,\quad
          W_4=-2\pi G\,(b_2S^{-1}b_2+2\,b_1S^{-1}b_3).

The angular parts are exact (:func:`.angular.harmonic_derivatives`); by the
Wigner--Eckart theorem each pair load is one radial number times a fixed
coupling :math:`C^{LM}_{\alpha\beta}` (checked, not assumed).
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.interpolate import BSpline

from ..invariants import CUBIC, QUARTIC_STRUCTURES
from .angular import harmonic_derivatives, mode_vectors, sphere_quadrature
from .local import _projector, _to_coefficients
from .radial import RadialData

ANGULAR_DEGREE = 24
MULTIPOLES = (0, 2, 4)


# ----------------------------------------------------------------------
# radial basis and stiffness
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class SplineSpace:
    r"""B-splines of degree ``degree`` on ``[0, R]`` with interior knots ``knots``, restricted per
    multipole to the regular functions (:math:`\psi^{(m)}(0)=0` for :math:`m<L`, and
    :math:`\psi'(0)=0` for :math:`L=0`)."""

    knots: np.ndarray            # full clamped knot vector
    degree: int
    radius: float

    @property
    def size(self) -> int:
        return self.knots.size - self.degree - 1

    def values(self, r: np.ndarray, derivative: int = 0) -> np.ndarray:
        """All basis functions (or a derivative) at ``r``: shape ``(size, len(r))``."""
        eye = np.eye(self.size)
        out = np.empty((self.size, np.size(r)))
        for k in range(self.size):
            spl = BSpline(self.knots, eye[k], self.degree, extrapolate=False)
            out[k] = np.nan_to_num(spl(r, nu=derivative) if derivative else spl(r))
        return out

    @functools.lru_cache(maxsize=None)
    def regular(self, L: int) -> np.ndarray:
        """Columns spanning the regular subspace for multipole ``L`` (``size x n_L``)."""
        orders = list(range(L)) if L > 0 else [1]
        rows = np.array([self.values(np.array([0.0]), m)[:, 0] for m in orders])
        _, s, Vt = np.linalg.svd(rows)
        rank = int(np.sum(s > 1e-12 * s.max()))
        return Vt[rank:].T

    @functools.lru_cache(maxsize=None)
    def stiffness(self, L: int) -> np.ndarray:
        """:math:`S_L` on the regular subspace (exact Gauss--Legendre per knot interval)."""
        breaks = np.unique(self.knots)
        x, w = np.polynomial.legendre.leggauss(self.degree + 3)
        r = (0.5 * (breaks[1:, None] - breaks[:-1, None]) * x + 0.5 * (breaks[1:, None] + breaks[:-1, None])).ravel()
        wr = (0.5 * (breaks[1:, None] - breaks[:-1, None]) * w).ravel()
        B0, B1 = self.values(r), self.values(r, 1)
        S = (B1 * wr * r**2) @ B1.T + L * (L + 1) * (B0 * wr) @ B0.T
        end = self.values(np.array([self.radius]))[:, 0]
        S += (L + 1) * self.radius * np.outer(end, end)
        T = self.regular(L)
        return T.T @ S @ T


def spline_space(r: np.ndarray, stride: int = 3, degree: int = 5) -> SplineSpace:
    """Knots at every ``stride``-th distinct grid radius (the grid is already structure-adapted)."""
    radii = np.unique(r)
    interior = radii[stride:-1:stride]
    R = float(radii[-1])
    knots = np.concatenate([np.zeros(degree + 1), interior, np.full(degree + 1, R)])
    return SplineSpace(knots=knots, degree=degree, radius=R)


# ----------------------------------------------------------------------
# angular couplings
# ----------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _angular(degree: int = ANGULAR_DEGREE):
    q = sphere_quadrature(degree)
    v = mode_vectors(q.n)                                   # (2, 5, K, 3): xi/r = (f/r) v0 + (h/r) v1
    return q, v


@functools.lru_cache(maxsize=None)
def coupling_tensors(degree: int = ANGULAR_DEGREE) -> dict:
    r"""Unit couplings :math:`C^{LM}_{\alpha\beta}\propto\oint Y_\alpha Y_\beta Y_{LM}` with
    :math:`\sum_{\alpha\beta}(C^{LM}_{\alpha\beta})^2=1` for every ``M``; ``{L: (2L+1, 5, 5)}``."""
    q, _ = _angular(degree)
    Y2 = harmonic_derivatives(2, 0, q.n)[0]
    out = {}
    for L in MULTIPOLES:
        YL = harmonic_derivatives(L, 0, q.n)[0]
        G = np.einsum("ak,bk,Mk,k->Mab", Y2, Y2, YL, q.w)
        out[L] = G / np.sqrt(np.einsum("Mab,Mab->M", G, G))[:, None, None]
    return out


@functools.lru_cache(maxsize=None)
def load_tables(degree: int = ANGULAR_DEGREE) -> dict:
    r"""Reduced angular factors of the loads and their Wigner--Eckart remainders.

    * ``"j1"``: ``(2, 2)`` [i, t] with :math:`\oint v^\alpha_t\cdot E^{(1)}_{i,M}=\theta\,\delta_{\alpha M}` (L = 2);
    * ``"j2"``: ``{L: (3, 2, 2)}`` [i, t, t'] with
      :math:`\oint(v^\alpha_t\otimes v^\beta_{t'}):E^{(2)}_{i,LM}=\theta\,C^{LM}_{\alpha\beta}`;
    * ``"j3"``: ``(4, 2, 2, 2, 6)`` [i, t, t', t'', s]: the L = 2 triple load
      :math:`\oint(v^\beta_t\otimes v^\gamma_{t'}\otimes v^\delta_{t''})\,\vdots\,E^{(3)}_{i,M}`
      as quartic structures in the slots :math:`(M,\beta,\gamma,\delta)`.
    """
    q, v = _angular(degree)
    C = coupling_tensors(degree)
    res = {}
    E1 = harmonic_derivatives(2, 1, q.n)                    # (2, 5, K, 3)
    A1 = np.einsum("taki,jMki,k->jtaM", v, E1, q.w)         # [i, t, alpha, M]
    j1 = np.einsum("jtaa->jt", A1) / 5
    res["j1"] = float(np.abs(A1 - j1[:, :, None, None] * np.eye(5)).max() / np.abs(A1).max())
    j2 = {}
    for L in MULTIPOLES:
        E2 = harmonic_derivatives(L, 2, q.n)                # (3, 2L+1, K, 3, 3)
        A2 = np.einsum("taki,ubkl,jMkil,k->jtuabM", v, v, E2, q.w)
        th = np.einsum("jtuabM,Mab->jtu", A2, C[L]) / (2 * L + 1)
        rest = A2 - np.einsum("jtu,Mab->jtuabM", th, C[L])
        res[f"j2_L{L}"] = float(np.abs(rest).max() / max(np.abs(A2).max(), 1e-300))
        j2[L] = th
    E3 = harmonic_derivatives(2, 3, q.n)                    # (4, 5, K, 3, 3, 3)
    A3 = np.einsum("tbki,uckl,wdkm,jMkilm,k->jtuwMbcd", v, v, v, E3, q.w, optimize=True)
    proj = _projector(4)
    flat = A3.reshape(4 * 8, 625)
    coef = flat @ proj.T
    rest = flat - coef @ QUARTIC_STRUCTURES.reshape(6, -1)
    res["j3"] = float(np.abs(rest).max() / np.abs(flat).max())
    return {"j1": j1, "j2": j2, "j3": coef.reshape(4, 2, 2, 2, 6), "residual": res}


# ----------------------------------------------------------------------
# radial loads
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class GravitySolution:
    """Galerkin data for one body: the spline space, per-mode linear potentials and pair loads."""

    space: SplineSpace
    psi: np.ndarray              # (4, n_basis, n_r): r^i psi_k^(i)
    beta1: np.ndarray            # (n_basis, N): L = 2 linear loads
    potential: np.ndarray        # (n_reg2, N): Galerkin coefficients of the linear potential
    phi: np.ndarray              # (4, N, n_r): r^i Phi_n^(i) of the linear potential
    beta2: dict                  # {L: (n_basis, N, N)} pair loads


def solve_gravity(data: RadialData, space: SplineSpace, G: float = 1.0) -> GravitySolution:
    """Assemble the loads and solve for the linear potentials (code units: G = 1)."""
    r = data.r
    tabs = load_tables()
    worst = max(tabs["residual"].values())
    if worst > 1e-10:
        raise RuntimeError(f"angular load factors violate Wigner-Eckart (remainder {worst:.2e})")
    R = data.factors[2:]                                    # (2, N, n_r): f/r, h/r
    wq = data.w * data.rho
    psi = np.stack([r**i * space.values(r, i) for i in range(4)])       # (4, nb, n_r)
    beta1 = np.einsum("jkr,tnr,jt,r->kn", psi[:2], R, tabs["j1"], wq)
    T2 = space.regular(2)
    c = -4 * np.pi * G * np.linalg.solve(space.stiffness(2), T2.T @ beta1)     # (n_reg, N)
    phi = np.einsum("jkr,km->jmr", psi, T2 @ c)
    beta2 = {L: 0.5 * np.einsum("jkr,tnr,umr,jtu,r->knm", psi[:3], R, R, tabs["j2"][L], wq, optimize=True)
             for L in MULTIPOLES}
    return GravitySolution(space=space, psi=psi, beta1=beta1, potential=c, phi=phi, beta2=beta2)


def gravity_couplings(order: int, data: RadialData, sol: GravitySolution, G: float = 1.0):
    r"""The self-gravity couplings :math:`W_k` in the format of :func:`.local._to_coefficients`."""
    tabs = load_tables()
    N = data.n_modes
    if order == 2:
        K = sol.beta1.T @ (sol.space.regular(2) @ sol.potential)        # beta1_n . c_m
        return 0.5 * (K + K.T)
    if order == 3:
        # W3 = int drho_2 Phi_1: slots (n: potential, m, p: pair); C^{2M}_{bc} projected on T
        C2 = coupling_tensors()[2]
        t = float(np.einsum("Mbc,Mbc->", C2, CUBIC) / np.einsum("abc,abc->", CUBIC, CUBIC))
        rest = np.abs(C2 - t * CUBIC).max()
        if rest > 1e-12:
            raise RuntimeError(f"L = 2 pair coupling is not proportional to tr(ABC) ({rest:.2e})")
        R = data.factors[2:]
        wq = data.w * data.rho
        c = 0.5 * np.einsum("jnr,tmr,upr,jtu,r->nmp", sol.phi[:3], R, R,
                            tabs["j2"][2], wq, optimize=True) * t
        return _to_coefficients(3, c[None])
    if order == 4:
        C = coupling_tensors()
        proj = _projector(4)
        c = np.zeros((6, N, N, N, N))
        for L in MULTIPOLES:
            T = sol.space.regular(L)
            S = sol.space.stiffness(L)
            bL = np.einsum("kl,knm->lnm", T, sol.beta2[L])                # loads on the regular space
            G2 = -2 * np.pi * G * np.einsum("lnm,lpq->nmpq", bL, np.linalg.solve(S, bL.reshape(len(S), -1))
                                            .reshape(bL.shape))
            P = np.einsum("Mab,Mcd->abcd", C[L], C[L]).reshape(-1)
            c += np.einsum("s,nmpq->snmpq", proj @ P, G2)
        R = data.factors[2:]
        wq = data.w * data.rho
        Z1 = (sol.phi[:, :, None, None, :] * R[None, None]).reshape(4 * N * 2 * N, -1)
        Z2 = (R[:, :, None, None, :] * R[None, None]).reshape(2 * N * 2 * N, -1)
        I = ((Z1 * wq) @ Z2.T).reshape(4, N, 2, N, 2, N, 2, N)
        c += np.einsum("jntmupwq,jtuws->snmpq", I, tabs["j3"], optimize=True) / factorial(3)
        return _to_coefficients(4, c)
    raise ValueError(f"order must be 2, 3 or 4, not {order}")

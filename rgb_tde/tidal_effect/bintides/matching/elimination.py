r"""Elimination of the fast second-order response: the effective quartic vertex (THEORY.md II.13).

An :math:`\ell=2` mode set leaves out the flow the star sets up at second order in
the amplitudes. Its dominant part is acoustic: the second-order volume change
:math:`j_2` of nearly incompressible (g-mode) motion is undone by sound waves, which
are fast compared with the retained g modes (THEORY.md II.6a). The flows those
sound waves carry are, in the anelastic separation, the gradients
:math:`\boldsymbol\eta=\nabla\chi`: they are mass-orthogonal to every anelastic
(:math:`\nabla\cdot\rho_0\boldsymbol\eta=0`, slow) flow. This module adds them back
by eliminating them statically:

.. math:: \boldsymbol\eta=\sum_{L=0,2,4}\sum_{M}\sum_kc^{LM}_k\nabla\big(\chi_k(r)Y_{LM}\big),
          \qquad \Delta V_4=\min_c\Big[\tfrac12c^{\sf T}Kc+c\cdot F(u)\Big]=-\tfrac12F^{\sf T}K^{-1}F,

with :math:`K` the second-order energy of :math:`\boldsymbol\eta` (internal energy,
background gravity, self-gravity) and :math:`F(u)` the part of the cubic energy linear
in :math:`\boldsymbol\eta` and quadratic in the retained modes,
:math:`3L_3(\xi,\xi,\eta)` plus the self-gravity cross terms
:math:`-4\pi G\,b_1(\eta)S^{-1}b_2(\xi,\xi)+\int\rho_0(\xi\otimes\eta):\nabla\nabla\Phi_1`.
For :math:`L=2` the flow is kept mass-orthogonal to the retained modes, which are
dynamical already. :math:`\chi_k` are quintic B-splines, regular at the centre.

By the Wigner--Eckart theorem :math:`F^{LM}_k=\sum u_{n\alpha}u_{m\beta}F^L_k(n,m)
C^{LM}_{\alpha\beta}`, so :math:`\Delta V_4` has the angular structure
:math:`\sum_MC^{LM}_{\alpha\beta}C^{LM}_{\gamma\delta}` and enters the canonical
:math:`(a,b)` exactly like the pair self-gravity of :mod:`.poisson`.

The same generic tables give the second-order energy of any degree-:math:`L` field;
:func:`degree_stiffness` is the :math:`K_2=\omega^2` gate for GYRE's
:math:`\ell=0,4` modes, which checks every degree-dependent ingredient.
"""

from __future__ import annotations

import functools
import itertools
from math import factorial

import numpy as np

from . import local, poisson
from .angular import harmonic_derivatives, sphere_quadrature
from .degree import degree_fields, gradient_factors
from .radial import RadialData

ANGULAR_DEGREE = 28
DEGREES = (0, 2, 4)


# ----------------------------------------------------------------------
# generic angular tables
# ----------------------------------------------------------------------
def _multilinear(order: int, slots, n: np.ndarray) -> dict:
    """Symmetric multilinear values of the order-``order`` local forms.

    ``slots``: ``order`` pairs ``(A (c_i, K, 3, 3), x (c_i, K, 3))``; slot ``i`` varies on its
    own leading axis. Returns ``{name: (c_1, ..., c_k, K)}`` by exact polarisation.
    """
    k = order
    K = n.shape[1]
    acc = None
    for eps in itertools.product((1.0, -1.0), repeat=k - 1):
        coef = (1.0,) + eps
        A = 0.0
        x = 0.0
        for i, ((Ai, xi), c) in enumerate(zip(slots, coef)):
            shape = [1] * k
            shape[i] = Ai.shape[0]
            A = A + c * Ai.reshape(shape + [K, 3, 3])
            x = x + c * xi.reshape(shape + [K, 3])
        vals = local.FORMS[order](local._scalars(A, x, np.broadcast_to(n.T, np.shape(x))))
        sign = float(np.prod(eps)) if eps else 1.0
        if acc is None:
            acc = {name: sign * v for name, v in vals.items()}
        else:
            for name, v in vals.items():
                acc[name] = acc[name] + sign * v
    norm = 1.0 / (factorial(k) * 2 ** (k - 1))
    return {name: norm * v for name, v in acc.items()}


def _check(residual: float, what: str) -> None:
    if residual > 1e-10:
        raise RuntimeError(f"{what}: angular factor violates rotation invariance ({residual:.2e})")


@functools.lru_cache(maxsize=None)
def self_tables(L: int, degree: int = ANGULAR_DEGREE) -> dict:
    r"""``{name: (4, 4)}``: :math:`\oint L_2(E^M_s,E^{M}_{s'})` for one degree-``L`` field (same ``M``;
    the tables are checked to be :math:`\propto\delta_{MM'}` and ``M``-independent)."""
    q = sphere_quadrature(degree)
    M, v = degree_fields(L, q.n)
    out = {}
    raw = {}
    for s, t in itertools.product(range(4), repeat=2):
        vals = _multilinear(2, [(M[s], v[s]), (M[t], v[t])], q.n)
        for name, val in vals.items():
            raw.setdefault(name, np.zeros((4, 4, 2 * L + 1, 2 * L + 1)))[s, t] = val @ q.w
    for name, tab in raw.items():
        diag = np.einsum("stmm->stm", tab)
        kappa = diag.mean(axis=-1)
        rest = np.abs(tab - np.einsum("st,mn->stmn", kappa, np.eye(2 * L + 1))).max()
        _check(rest / max(np.abs(tab).max(), 1e-300), f"L={L} self table {name}")
        out[name] = kappa
    return out


@functools.lru_cache(maxsize=None)
def cross_tables(L: int, degree: int = ANGULAR_DEGREE) -> dict:
    r"""``{name: (4, 4, 4)}``: :math:`\oint L_3(E^{2\alpha}_t,E^{2\beta}_{t'},E^{LM}_s)
    =\theta[t,t',s]\,C^{LM}_{\alpha\beta}` (Wigner--Eckart, checked)."""
    q = sphere_quadrature(degree)
    M2, v2 = degree_fields(2, q.n)
    ML, vL = degree_fields(L, q.n)
    C = poisson.coupling_tensors()[L]                                   # (2L+1, 5, 5)
    out, rest, scale = {}, {}, {}
    for t, u in itertools.combinations_with_replacement(range(4), 2):
        for s in range(4):
            vals = _multilinear(3, [(M2[t], v2[t]), (M2[u], v2[u]), (ML[s], vL[s])], q.n)
            for name, val in vals.items():
                tab = val @ q.w                                          # (5, 5, 2L+1)
                th = np.einsum("abM,Mab->", tab, C) / (2 * L + 1)
                rest[name] = max(rest.get(name, 0.0), np.abs(tab - th * np.moveaxis(C, 0, -1)).max())
                scale[name] = max(scale.get(name, 0.0), np.abs(tab).max())
                arr = out.setdefault(name, np.zeros((4, 4, 4)))
                arr[t, u, s] = arr[u, t, s] = th
    for name in out:                        # remainders relative to the largest entry of the table
        _check(rest[name] / max(scale[name], 1e-300), f"L={L} cross table {name}")
    return out


@functools.lru_cache(maxsize=None)
def gravity_tables(L: int, degree: int = ANGULAR_DEGREE) -> tuple[np.ndarray, np.ndarray]:
    r"""``ang1`` (2, 4): :math:`\oint v^{LM}_s\cdot E^{(1)}_{i,LM}`; ``ang2`` (3, 4, 4):
    :math:`\oint(v^{2\beta}_t\otimes v^{LM}_s):E^{(2)}_{i,2\alpha}=\theta\,C^{LM}_{\alpha\beta}`."""
    q = sphere_quadrature(degree)
    _, vL = degree_fields(L, q.n)
    _, v2 = degree_fields(2, q.n)
    E1 = harmonic_derivatives(L, 1, q.n)                                # (2, 2L+1, K, 3)
    tab1 = np.einsum("smki,jnki,k->jsmn", vL, E1, q.w)
    ang1 = np.einsum("jsmm->js", tab1) / (2 * L + 1)
    _check(np.abs(tab1 - np.einsum("js,mn->jsmn", ang1, np.eye(2 * L + 1))).max()
           / max(np.abs(tab1).max(), 1e-300), f"L={L} load table")
    E2 = harmonic_derivatives(2, 2, q.n)                                # (3, 5, K, 3, 3)
    C = poisson.coupling_tensors()[L]
    tab2 = np.einsum("tbki,sMkj,pakij,k->ptsabM", v2, vL, E2, q.w, optimize=True)
    ang2 = np.einsum("ptsabM,Mab->pts", tab2, C) / (2 * L + 1)
    _check(np.abs(tab2 - np.einsum("pts,Mab->ptsabM", ang2, C)).max() / max(np.abs(tab2).max(), 1e-300),
           f"L={L} potential cross table")
    return ang1, ang2


# ----------------------------------------------------------------------
# second-order energy of degree-L fields (local + Galerkin self-gravity)
# ----------------------------------------------------------------------
def _local_stiffness(L: int, data: RadialData, Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """2 L2 between the degree-L fields with radial factors ``Ra`` (4, A, r) and ``Rb`` (4, B, r)."""
    tabs = self_tables(L)
    K = 0.0
    for name, parts in local.radial_weights(2, data).items():
        w = data.w * sum(parts.values())
        K = K + 2 * np.einsum("sar,tbr,r,st->ab", Ra, Rb, w, tabs[name], optimize=True)
    return K


def _loads(L: int, data: RadialData, sol: poisson.GravitySolution, R: np.ndarray) -> np.ndarray:
    """Galerkin loads b1 (n_psi, A) of degree-L fields with radial factors ``R`` (4, A, r)."""
    ang1, _ = gravity_tables(L)
    return np.einsum("jkr,sar,js,r->ka", sol.psi[:2], R, ang1, data.w * data.rho, optimize=True)


def _potential_solve(L: int, sol: poisson.GravitySolution, b: np.ndarray, G: float) -> np.ndarray:
    """Galerkin potential coefficients (full basis) of loads ``b`` (n_psi, ...): -4 pi G S^-1 b."""
    T = sol.space.regular(L)
    shape = b.shape
    c = np.linalg.solve(sol.space.stiffness(L), T.T @ b.reshape(shape[0], -1))
    return (-4 * np.pi * G * T @ c).reshape(shape)


def degree_stiffness(L: int, data: RadialData, sol: poisson.GravitySolution, G: float = 1.0) -> np.ndarray:
    r""":math:`K_{nm}` of the degree-``L`` modes in ``data`` (shape ``(N, N)``); equals
    :math:`\omega^2\delta` for eigenmodes up to the data's consistency (THEORY.md II.11)."""
    R = data.factors
    K = _local_stiffness(L, data, R, R)
    b = _loads(L, data, sol, R)
    K = K + b.T @ _potential_solve(L, sol, b, G)
    return 0.5 * (K + K.T)


# ----------------------------------------------------------------------
# the elimination
# ----------------------------------------------------------------------
def _gradient_basis(L: int, space: poisson.SplineSpace, r: np.ndarray, flows: str = "gradient") -> np.ndarray:
    """Radial factors (4, n_basis, r) of the flows of degree L.

    ``"gradient"``: grad(chi_k Y_LM), the fast (acoustic) flows of the anelastic separation (default).
    ``"horizontal"``: q_k(r) grad_Omega Y_LM for L > 0 and radial s_k(r) Y n for L = 0 -- the flows
    that relieve the compression without radial motion (the buoyancy-dominated limit); a
    sensitivity variant, not the default.
    """
    if flows == "gradient":
        # chi ~ r^L at the centre; for L = 0 also chi(0) = 0 (a constant chi has no gradient)
        T = space.regular(max(L, 2))
        chi = [T.T @ space.values(r, d) for d in range(3)]
        return gradient_factors(chi[0], chi[1], chi[2], r)
    if flows == "horizontal":
        T = space.regular(max(L - 1, 1))                 # q ~ r^(L-1), s ~ r at the centre
        q = [T.T @ space.values(r, d) for d in range(2)]
        zero = np.zeros_like(q[0])
        if L == 0:
            return np.stack([q[1], zero, q[0] / r, zero])
        return np.stack([zero, q[1], zero, q[0] / r])
    raise ValueError(f"unknown flow family {flows!r}")


@functools.lru_cache(maxsize=None)
def _projector4(L: int) -> np.ndarray:
    C = poisson.coupling_tensors()[L]
    P = np.einsum("Mab,Mcd->abcd", C, C).reshape(-1)
    return local._projector(4) @ P


def response_matrices(data: RadialData, sol: poisson.GravitySolution, space: poisson.SplineSpace,
                      L: int, G: float = 1.0, flows: str = "gradient") -> dict:
    r"""``K`` (stiffness of the gradient flows of degree ``L``), ``F`` (n_basis, N, N), the constraint
    matrix (``L = 2``), and the reduced inverse ``Kinv`` on the constrained space."""
    r = data.r
    Re = _gradient_basis(L, space, r, flows)                            # (4, nb, r)
    nb = Re.shape[1]
    K = _local_stiffness(L, data, Re, Re)
    b_eta = _loads(L, data, sol, Re)
    K = K + b_eta.T @ _potential_solve(L, sol, b_eta, G)
    K = 0.5 * (K + K.T)
    # F: local cubic cross terms
    R2 = data.factors                                                   # (4, N, r) retained l = 2
    N = R2.shape[1]
    Z = (R2[:, :, None, None, :] * R2[None, None]).reshape(16 * N * N, -1)
    tabs = cross_tables(L)
    F = np.zeros((nb, N, N))
    for name, parts in local.radial_weights(3, data).items():
        w = data.w * sum(parts.values())
        I = (Z * w) @ Re.reshape(4 * nb, -1).T                           # (16 N^2, 4 nb)
        I = I.reshape(4, N, 4, N, 4, nb)
        F += 3 * np.einsum("anbmsk,abs->knm", I, tabs[name], optimize=True)
    # F: self-gravity cross terms
    F += np.einsum("ka,knm->anm", _potential_solve(L, sol, b_eta, G), sol.beta2[L])
    _, ang2 = gravity_tables(L)
    Fb = np.einsum("jnr,tmr,skr,jts,r->knm", sol.phi[:3], R2[2:], Re, ang2[:, 2:], data.w * data.rho,
                   optimize=True)
    F += 0.5 * (Fb + Fb.transpose(0, 2, 1))
    F = 0.5 * (F + F.transpose(0, 2, 1))
    f2 = data.w * data.rho * r**2                                       # mass matrix of the flows
    Mass = np.einsum("r,ar,br->ab", f2, Re[2], Re[2]) + L * (L + 1) * np.einsum("r,ar,br->ab", f2, Re[3], Re[3])
    out = {"K": K, "F": F, "M": 0.5 * (Mass + Mass.T)}
    if L == 2:                                  # mass-orthogonal to the retained modes
        Cn = np.einsum("r,skr,snr->kn", data.w * data.rho * r**2,
                       Re[2:], R2[2:] * np.array([1.0, 6.0])[:, None, None])
        _, sv, Vt = np.linalg.svd(Cn.T)
        Zc = Vt[np.sum(sv > 1e-12 * sv.max()):].T
    else:
        Zc = np.eye(nb)
    Kr = Zc.T @ K @ Zc
    evals = np.linalg.eigvalsh(Kr)
    out.update(constraint_space=Zc, min_eigenvalue=float(evals[0]), max_eigenvalue=float(evals[-1]))
    if evals[0] <= 0:
        raise RuntimeError(f"L={L}: the gradient-flow stiffness is not positive definite ({evals[0]:.3e})")
    return out


def eliminated_quartic(data: RadialData, sol: poisson.GravitySolution, stride: int = 3, degree: int = 5,
                       background_r: np.ndarray | None = None, G: float = 1.0, degrees=DEGREES,
                       margin: float = 2.0, flows: str = "gradient") -> tuple:
    r"""Canonical ``(a, b)`` of the eliminated quartic and per-degree diagnostics.

    The flows are expanded in the eigenvectors :math:`e` of :math:`K` with respect to their mass
    matrix (frequencies :math:`\omega_e`). A flow is slaved to the pair :math:`(n,m)` only if
    :math:`\omega_e\ge` ``margin`` :math:`(\omega_n+\omega_m)`. The squared frequency ratio
    is only a nominal adiabatic error scale for this restricted basis, not a controlled bound;
    this routine is an experimental intrinsic-:math:`V_4` diagnostic. Slower flows are left out
    like any omitted mode. Then

    .. math:: \Delta V_4=-\tfrac12\sum_e\frac1{\omega_e^2}\Big(\sum_{nm}s_{e,nm}F_{e,nm}u_nu_m\Big)^2,
              \qquad s_{e,nm}=[\omega_e\ge{\rm margin}\,(\omega_n+\omega_m)],

    a sum of squares (so it only lowers :math:`V_4`), with the angular structure of THEORY.md II.13.
    ``margin=0`` is the plain static elimination of every gradient flow.
    """
    import scipy.linalg as sl

    r = data.r if background_r is None else background_r
    space = poisson.spline_space(r, stride, degree)
    N = data.n_modes
    pair = data.omega[:, None] + data.omega[None, :]
    c = np.zeros((6, N, N, N, N))
    info = {}
    for L in degrees:
        m = response_matrices(data, sol, space, L, G, flows)
        Z = m["constraint_space"]
        lam, V = sl.eigh(Z.T @ m["K"] @ Z, Z.T @ m["M"] @ Z)        # V^T M V = 1
        if lam[0] <= 0:
            raise RuntimeError(f"L={L}: a gradient flow has non-positive stiffness ({lam[0]:.3e})")
        w = np.sqrt(lam)
        Fe = np.einsum("ke,knm->enm", Z @ V, m["F"])               # (n_flows, N, N)
        keep = w[:, None, None] >= margin * pair[None]
        Fk = (Fe * keep).reshape(len(w), -1)
        D = -0.5 * np.einsum("ea,e,eb->ab", Fk, 1.0 / lam, Fk).reshape(N, N, N, N)
        full = -0.5 * np.einsum("ea,e,ea->a", Fe.reshape(len(w), -1), 1.0 / lam, Fe.reshape(len(w), -1))
        kept = np.diag(D.reshape(N * N, N * N))
        c += np.einsum("s,nmpq->snmpq", _projector4(L), D)
        info[L] = {"lowest_flow_frequencies": w[:4].tolist(), "basis": int(len(w)),
                   "kept_fraction_diagonal": (kept / np.where(full != 0, full, 1)).reshape(N, N).diagonal().tolist()}
    return local._to_coefficients(4, c), info

r"""The local part of the stellar energy: internal energy and background gravity.

THEORY.md II.8 writes the potential energy of a displacement exactly as

.. math:: \mathcal V=\int R(J)\,d^3x+\int\rho_0\,\mathcal B(\boldsymbol\xi)\,d^3x+W[\delta\rho],

with :math:`R(J)=F(J)-F(1)-F'(1)(J-1)` (internal energy minus its linear
part), :math:`\mathcal B=\Phi_0(|\boldsymbol x+\boldsymbol\xi|)-\Phi_0(r)-g\,
\hat{\boldsymbol n}\cdot\boldsymbol\Omega(\boldsymbol\xi)` (background gravity
minus the pressure work, :math:`J-1=\nabla\cdot\boldsymbol\Omega`) and
:math:`W[\delta\rho]` the self-energy of the Eulerian density change
(:mod:`.poisson`). This module expands the two local terms to orders 2, 3, 4
and turns them into invariant mode couplings.

Every term is :math:`\int w(r)\,P(\mathsf A,\boldsymbol\xi/r;\hat{\boldsymbol n})\,
d^3x`: a radial weight times a homogeneous polynomial of the displacement
gradient :math:`\mathsf A` and of :math:`\boldsymbol\xi/r` (:data:`FORMS`,
:func:`radial_weights`). With :math:`\boldsymbol\xi=\sum u_{n\alpha}\boldsymbol
\Psi_{n\alpha}`, each mode field is :math:`\sum_tR^n_t(r)\,E^\alpha_t(\hat n)` for
the four radial factors :math:`R=(f',h',f/r,h/r)` and the angular pairs
:math:`E_t=(M_t,v_t)` of :mod:`.angular` (:math:`v_1=v_2=0`,
:math:`v_3=Y\hat n`, :math:`v_4=\boldsymbol G`). A coupling is therefore

.. math:: \sum_{t_1..t_k}\Big[\int r^2w\,R^{n_1}_{t_1}\cdots R^{n_k}_{t_k}\,dr\Big]
          \Big[\oint L_P(E^{\alpha_1}_{t_1},\dots,E^{\alpha_k}_{t_k})\,d\Omega\Big],

with :math:`L_P` the symmetric multilinear form of :math:`P` (exact
polarisation). The angular factor is an invariant tensor in
:math:`\alpha_1..\alpha_k` and is projected on the invariant structures of
:mod:`..invariants` once per polynomial; the sphere quadrature is exact.

Nothing here differentiates the density data except :math:`\rho_0'` (needed by
:math:`\Phi_0'''`); the :math:`\rho_0''` of :math:`\Phi_0''''` is integrated by
parts (THEORY.md II.8). All weights are in code units with :math:`G=1`.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import numpy as np

from ..invariants import CUBIC, QUARTIC_GRAM, QUARTIC_STRUCTURES, canonical_quartic
from .angular import mode_matrices, mode_vectors, sphere_quadrature
from .radial import RadialData

#: Exact for every integrand here (products of four gradients and n-factors).
ANGULAR_DEGREE = 24
N_TYPES = 4


# ----------------------------------------------------------------------
# the local polynomials
# ----------------------------------------------------------------------
def _scalars(A: np.ndarray, x: np.ndarray, n: np.ndarray) -> dict:
    """The scalar building blocks of every local polynomial."""
    AA = A @ A
    t1 = np.trace(A, axis1=-2, axis2=-1)
    t2 = np.trace(AA, axis1=-2, axis2=-1)
    t3 = np.einsum("...ij,...ji->...", AA, A)
    a = np.einsum("...i,...i->...", n, x)
    return dict(
        t1=t1, j2=0.5 * (t1**2 - t2), j3=(t1**3 - 3 * t1 * t2 + 2 * t3) / 6,
        a=a, b2=np.einsum("...i,...i->...", x, x) - a**2,
        nAx=np.einsum("...i,...ij,...j->...", n, A, x),
        nA2x=np.einsum("...i,...ij,...j->...", n, AA, x),
        nAn=np.einsum("...i,...ij,...j->...", n, A, n))


def _order2(s):
    return {"R2": 0.5 * s["t1"]**2,
            "g": 0.5 * s["b2"] - 0.5 * (s["a"] * s["t1"] - s["nAx"]),
            "phi2": 0.5 * s["a"]**2}


def _order3(s):
    a, b2, t1, j2 = s["a"], s["b2"], s["t1"], s["j2"]
    return {"R_F2": t1 * j2,
            "R_F3": t1**3 / 6,
            "g": -0.5 * a * b2 - (j2 * a - t1 * s["nAx"] + s["nA2x"]) / 3,
            "phi2": 0.5 * a * b2,
            "phi3": a**3 / 6}


def _order4(s):
    a, b2, t1, j2 = s["a"], s["b2"], s["t1"], s["j2"]
    return {"R_F2": 0.5 * (j2**2 + 2 * t1 * s["j3"]),
            "R_F3": 0.5 * t1**2 * j2,
            "R_F4": t1**4 / 24,
            "g": 0.5 * a**2 * b2 - b2**2 / 8,
            "phi2": 0.5 * (b2**2 / 4 - a**2 * b2),
            "phi3": 0.25 * a**2 * b2,
            "phi4": a**4 / 24,
            "drho": a**3 * s["nAn"]}


#: ``FORMS[k](scalars)`` -> {name: P_name}: the order-k local polynomials (THEORY.md II.8).
#: Their radial weights are :func:`radial_weights`; "R..." are internal energy, the rest
#: background gravity minus pressure work.
FORMS = {2: _order2, 3: _order3, 4: _order4}


def local_density(order: int, A, x, n, weights: dict) -> np.ndarray:
    """The order-``order`` local energy density for fields ``A`` (..., 3, 3), ``x`` = xi/r (..., 3).

    ``weights`` maps each polynomial name to its weight at the points (broadcastable);
    a readable reference for the tests, not used in the coupling assembly.
    """
    polys = FORMS[order](_scalars(np.asarray(A), np.asarray(x), np.asarray(n)))
    return sum(np.asarray(weights[name]) * value for name, value in polys.items())


# ----------------------------------------------------------------------
# radial weights
# ----------------------------------------------------------------------
def radial_weights(order: int, bg: RadialData) -> dict:
    r"""``{polynomial: {part: weight(r)}}`` for the local terms of ``order``.

    Parts: ``pressure`` (fixed :math:`\Gamma_1`), ``eos1``/``eos2`` (the terms linear in
    :math:`\Gamma_1'`, :math:`\Gamma_1''`), ``gravity`` (background gravity and pressure
    work), ``gravity_drho`` (the gravity terms that contain :math:`\rho_0'`). The surface
    term of the :math:`\rho_0''` integration by parts is in :func:`surface_weights`.
    """
    r, rho, p, G1, g, d = bg.r, bg.rho, bg.pressure, bg.gamma1, bg.gravity, bg.drho
    four_pi = 4 * np.pi
    gr = g * r
    phi2r2 = four_pi * rho * r**2 - 2 * gr                       # Phi0'' r^2
    phi3r3_rest = -2 * phi2r2 + 2 * gr                           # Phi0''' r^3 without 4 pi rho'
    phi3r3_drho = four_pi * d * r**3
    if order == 2:
        return {"R2": {"pressure": G1 * p}, "g": {"gravity": rho * gr}, "phi2": {"gravity": rho * phi2r2}}
    F3 = {"pressure": -p * G1 * (G1 + 1), "eos1": -p * bg.dgamma1}
    if order == 3:
        return {"R_F2": {"pressure": G1 * p}, "R_F3": F3,
                "g": {"gravity": rho * gr}, "phi2": {"gravity": rho * phi2r2},
                "phi3": {"gravity": rho * phi3r3_rest, "gravity_drho": rho * phi3r3_drho}}
    if order == 4:
        F4 = {"pressure": p * G1 * (G1 + 1) * (G1 + 2), "eos1": 3 * p * (G1 + 1) * bg.dgamma1,
              "eos2": p * bg.d2gamma1}
        # Phi0'''' r^4 = 4 pi rho'' r^4 - 2 Phi0''' r^3 + 4 Phi0'' r^2 - 4 g r; the rho'' part is
        # integrated by parts into -4 pi rho'(2 rho r^3 + rho' r^4) (a^4/24) - (2 pi/3) rho rho' r^3 a^3 nAn
        phi4_rest = rho * (-2 * phi3r3_rest + 4 * phi2r2 - 4 * gr)
        phi4_drho = rho * (-2 * phi3r3_drho) - four_pi * d * (2 * rho * r**3 + d * r**4)
        return {"R_F2": {"pressure": G1 * p}, "R_F3": F3, "R_F4": F4,
                "g": {"gravity": rho * gr}, "phi2": {"gravity": rho * phi2r2},
                "phi3": {"gravity": rho * phi3r3_rest, "gravity_drho": rho * phi3r3_drho},
                "phi4": {"gravity": phi4_rest, "gravity_drho": phi4_drho},
                "drho": {"gravity_drho": -(2 * np.pi / 3) * rho * d * r**3}}
    raise ValueError(f"order must be 2, 3 or 4, not {order}")


def surface_weights(order: int, bg: RadialData) -> dict:
    r"""Point terms at the surface: ``{polynomial: {part: value}}`` multiplying
    :math:`R^2\oint P\,d\Omega` (the :math:`\rho_0''` integration by parts at order 4)."""
    if order != 4:
        return {}
    R = bg.surface["R"]
    return {"phi4": {"gravity_drho": 4 * np.pi * bg.surface["rho"] * bg.surface["drho"] * R**4}}


# ----------------------------------------------------------------------
# angular tables
# ----------------------------------------------------------------------
def _angular_fields(degree: int):
    q = sphere_quadrature(degree)
    M = mode_matrices(q.n)                               # (4, 5, K, 3, 3)
    v = np.zeros((N_TYPES, 5, q.size, 3))
    v[2:] = mode_vectors(q.n)                            # types 3, 4 carry xi/r
    return q, M, v


def _structures(order: int) -> np.ndarray:
    """The invariant structures of ``order`` as ``(n_structures,) + (5,) * order`` tensors."""
    if order == 2:
        return np.eye(5)[None]
    if order == 3:
        return CUBIC[None]
    return QUARTIC_STRUCTURES


@functools.lru_cache(maxsize=None)
def _projector(order: int) -> np.ndarray:
    S = _structures(order).reshape(len(_structures(order)), -1)
    gram = S @ S.T if order != 4 else QUARTIC_GRAM
    return np.linalg.pinv(gram, rcond=1e-12) @ S        # (n_structures, 5**order)


@functools.lru_cache(maxsize=None)
def angular_tables(order: int, degree: int = ANGULAR_DEGREE) -> tuple[dict, dict]:
    r"""Projected angular factors ``{polynomial: (4,)*order + (n_structures,)}`` and the
    largest non-invariant remainder per polynomial.

    Entry ``[t_1..t_k, s]`` is the coefficient of structure ``s`` in
    :math:`\oint L_P(E^{\alpha_1}_{t_1},\dots,E^{\alpha_k}_{t_k})d\Omega`. Only sorted
    type tuples are integrated; the others follow by permuting the component axes
    (``L_P`` is symmetric), which the tests check against direct evaluation.
    """
    q, M, v = _angular_fields(degree)
    n = q.n.T                                            # (K, 3)
    k = order
    proj = _projector(order)
    S_full = _structures(order)
    names = list(FORMS[order](_scalars(np.zeros((1, 3, 3)), np.zeros((1, 3)), np.zeros((1, 3)))).keys())
    raw = {name: np.zeros((N_TYPES,) * k + (5,) * k) for name in names}
    signs = list(itertools.product((1.0, -1.0), repeat=k - 1))
    from math import factorial
    norm = 1.0 / (factorial(k) * 2 ** (k - 1))
    for tup in itertools.combinations_with_replacement(range(N_TYPES), k):
        acc = {name: 0.0 for name in names}
        for eps in signs:
            coef = (1.0,) + eps
            # slot i varies its component on axis i of a (5,)*k grid
            A = 0.0
            x = 0.0
            for i, (t, c) in enumerate(zip(tup, coef)):
                shape = [1] * k + [q.size]
                shape[i] = 5
                A = A + c * M[t].reshape(shape + [3, 3])
                x = x + c * v[t].reshape(shape + [3])
            values = FORMS[order](_scalars(A, x, np.broadcast_to(n, np.shape(x))))
            sign = np.prod(eps) if eps else 1.0
            for name in names:
                acc[name] = acc[name] + sign * values[name]
        for name in names:
            block = norm * np.einsum("...k,k->...", acc[name], q.w)      # (5,)*k
            for perm in set(itertools.permutations(range(k))):
                raw[name][tuple(tup[p] for p in perm)] = block.transpose(perm)
    tables, residual = {}, {}
    for name in names:
        flat = raw[name].reshape((N_TYPES**k, 5**k))
        coef = flat @ proj.T                                             # (4^k, n_structures)
        rest = flat - coef @ S_full.reshape(len(S_full), -1)
        scale = max(np.abs(flat).max(), 1e-300)
        tables[name] = coef.reshape((N_TYPES,) * k + (len(S_full),))
        residual[name] = float(np.abs(rest).max() / scale)
    return tables, residual


# ----------------------------------------------------------------------
# radial integrals and assembly
# ----------------------------------------------------------------------
def _contract(order: int, R: np.ndarray, weight: np.ndarray, table: np.ndarray) -> np.ndarray:
    """``sum_t [int w prod R] * table[t, s]`` -> ``(n_structures,) + (N,) * order``."""
    active = [t for t in range(N_TYPES) if np.any(np.take(table, t, axis=0))]
    Ra = R[active]                                                       # (T, N, n_r)
    tab = table[np.ix_(*([active] * order))] if order else table
    T, N, _ = Ra.shape
    if order == 2:
        I = np.einsum("anr,bmr,r->anbm", Ra, Ra, weight)
        return np.einsum("anbm,abs->snm", I, tab)
    if order == 3:
        Z = (Ra[:, :, None, None, :] * Ra[None, None]).reshape(T * N * T * N, -1)
        I = ((Z * weight) @ Ra.reshape(T * N, -1).T).reshape(T, N, T, N, T, N)
        return np.einsum("anbmcp,abcs->snmp", I, tab, optimize=True)
    Z = (Ra[:, :, None, None, :] * Ra[None, None]).reshape(T * N * T * N, -1)
    I = ((Z * weight) @ Z.T).reshape(T, N, T, N, T, N, T, N)
    return np.einsum("anbmcpdq,abcds->snmpq", I, tab, optimize=True)


def _to_coefficients(order: int, c: np.ndarray):
    """Structure coefficients of the potential -> the package's coupling arrays.

    Order 2: :math:`K` with :math:`V_2=\tfrac12\sum K_{nm}u_n\cdot u_m`; order 3: :math:`k`
    with :math:`V_3=\tfrac16\sum k\,{\rm tr}(UUU)`; order 4: canonical ``(a, b)``.
    """
    if order == 2:
        K = c[0]
        return K + K.T                                                   # 2 * symmetric part
    if order == 3:
        k = c[0]
        return sum(np.transpose(k, p) for p in itertools.permutations(range(3)))
    a = 24 * (c[0] + c[1].transpose(0, 2, 1, 3) + c[2].transpose(0, 3, 1, 2))
    b = 24 * (c[3] + c[4].transpose(0, 1, 3, 2) + c[5].transpose(0, 2, 1, 3))
    return canonical_quartic(a, b)


def local_couplings(order: int, data: RadialData, degree: int = ANGULAR_DEGREE) -> dict:
    r"""The local (internal-energy + background-gravity) couplings of ``order``, by part.

    Returns ``{part: coefficients}`` in the format of :func:`_to_coefficients`, with
    parts as in :func:`radial_weights`; the sum over parts is the local total.
    """
    tables, residual = angular_tables(order, degree)
    worst = max(residual.values())
    if worst > 1e-10:
        raise RuntimeError(f"angular factors are not rotation invariant (remainder {worst:.2e})")
    weights = radial_weights(order, data)
    out = {}
    for name, parts in weights.items():
        for part, w in parts.items():
            if not np.any(w):
                continue
            c = _contract(order, data.factors, data.w * w, tables[name])
            out[part] = c if part not in out else out[part] + c
    # surface terms: R^2 * value * (the polynomial at r = R) -- a point weight
    for name, parts in surface_weights(order, data).items():
        R = data.surface["R"]
        end = _end_factors(data)
        for part, value in parts.items():
            if value == 0:
                continue
            c = _contract(order, end, np.array([R**2 * value]), tables[name])
            out[part] = c if part not in out else out[part] + c
    return {part: _to_coefficients(order, c) for part, c in out.items()}


def _end_factors(data: RadialData) -> np.ndarray:
    """The radial factors at r = R, shape ``(4, N, 1)``."""
    return data.surface["factors"]

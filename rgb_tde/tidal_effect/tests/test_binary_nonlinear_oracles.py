"""Independent checks of the cubic and quartic couplings (milestones M2, M4, M5).

* pointwise: every local polynomial of THEORY.md II.8 against the exact Taylor
  coefficients (Cauchy integral in a complex amplitude) of the exact local energy
  -- exact determinant, an exact adiabatic EOS with Gamma1' and Gamma1'', an
  analytic Phi_0 evaluated at the displaced point, and the pressure-work vector
  built from the cofactor matrix;
* the Piola identity div Omega = J - 1 for a polynomial displacement field;
* the rho'' integration by parts on an analytic star;
* the Galerkin self-gravity at orders 2-4 against the strong Eulerian form:
  exact polynomial density changes delta rho_k = (-1)^k/k! d^k(rho xi^k) of an
  analytic star, projected on multipoles, with exact radial Green's integrals;
* the cubic couplings against the reference package: equal for a convective star,
  and for MAMS1Msun different by exactly the hydrostatic residual of the data.
"""

import functools
import itertools
import os
from math import factorial

import numpy as np
import pytest

from bintides.invariants import cubic_energy, quartic_energy
from bintides.matching import local, poisson
from bintides.matching.angular import C_Y, harmonic_derivatives, sphere_quadrature
from bintides.matching.radial import RadialData
from bintides.stf import BASIS

RNG = np.random.default_rng(20261020)


# ----------------------------------------------------------------------
# pointwise jet oracle
# ----------------------------------------------------------------------
PHI0 = (0.7, -0.4, 0.15)            # Phi_0 = a s^2 + b s^4 + c s^6 (any smooth potential)


def _phi0(s2):
    a, b, c = PHI0
    return a * s2 + b * s2**2 + c * s2**3


def _background(r):
    a, b, c = PHI0
    g = 2 * a * r + 4 * b * r**3 + 6 * c * r**5
    phi = [None, g, 2 * a + 12 * b * r**2 + 30 * c * r**4, 24 * b * r + 120 * c * r**3, 24 * b + 360 * c * r**2]
    four_pi = 4 * np.pi
    rho = (6 * a + 20 * b * r**2 + 42 * c * r**4) / four_pi        # Poisson: rho = (Phi'' + 2 Phi'/r) / 4 pi
    return dict(g=g, phi=phi, rho=rho)


def _exact_energy(eps, A, x, n, r, p0, G1, dG1, d2G1, bg):
    """Exact local energy density R(J) + rho0 B for amplitude eps (complex allowed)."""
    xi = r * x
    J = np.linalg.det(np.eye(3) + eps * A)
    # R(J) = -int_1^J [p(J') - p0] dJ' along the straight path, p = p0 exp(G1 y + dG1 y^2/2 + d2G1 y^3/6), y = -ln J
    s, w = np.polynomial.legendre.leggauss(60)
    s, w = 0.5 * (s + 1), 0.5 * w
    Jp = 1 + s * (J - 1)
    y = -np.log(Jp)
    p = p0 * np.exp(G1 * y + dG1 * y**2 / 2 + d2G1 * y**3 / 6)
    R = -(J - 1) * np.sum(w * (p - p0))
    # pressure-work vector from the cofactor matrix: Omega = xi + (xi t1 - A xi)/2 + cof(A)^T xi / 3
    Ae = eps * A
    xe = eps * xi
    cof = np.linalg.det(Ae) * np.linalg.inv(Ae).T
    Omega = xe + 0.5 * (xe * np.trace(Ae) - Ae @ xe) + cof.T @ xe / 3
    X = r * n + xe
    B = _phi0(X @ X) - _phi0(r * r) - bg["g"] * (n @ Omega)
    return R + bg["rho"] * B


def _taylor(fun, order_max=4, radius=0.05, K=48):
    eps = radius * np.exp(2j * np.pi * np.arange(K) / K)
    vals = np.array([fun(e) for e in eps])
    return [float(np.real(np.mean(vals * eps**(-k)))) for k in range(order_max + 1)]


@pytest.mark.parametrize("trial", range(4))
def test_local_polynomials_against_the_exact_local_energy(trial):
    rng = np.random.default_rng(trial)
    A = rng.normal(size=(3, 3))
    x = rng.normal(size=3)
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    r = rng.uniform(0.2, 0.9)
    p0, G1, dG1, d2G1 = rng.uniform(0.5, 2), rng.uniform(1.2, 1.8), rng.normal() * 0.3, rng.normal() * 0.3
    bg = _background(r)
    coeffs = _taylor(lambda e: _exact_energy(e, A, x, n, r, p0, G1, dG1, d2G1, bg))
    rho, g, phi = bg["rho"], bg["g"], bg["phi"]
    rho1 = (40 * PHI0[1] * r + 168 * PHI0[2] * r**3) / (4 * np.pi)          # rho' of the model
    rho2 = (40 * PHI0[1] + 504 * PHI0[2] * r**2) / (4 * np.pi)              # rho''
    # Phi'''' and Phi''' reconstructed from rho', rho'' with the formulas of THEORY.md II.8
    phi2 = 4 * np.pi * rho - 2 * g / r
    phi3 = 4 * np.pi * rho1 - 2 * phi2 / r + 2 * g / r**2
    phi4 = 4 * np.pi * rho2 - 2 * phi3 / r + 4 * phi2 / r**2 - 4 * g / r**3
    assert np.allclose([phi2, phi3, phi4], phi[2:], rtol=1e-12)
    F3 = -p0 * (G1 * (G1 + 1) + dG1)
    F4 = p0 * (G1 * (G1 + 1) * (G1 + 2) + 3 * (G1 + 1) * dG1 + d2G1)
    weights = {
        2: {"R2": G1 * p0, "g": rho * g * r, "phi2": rho * phi2 * r**2},
        3: {"R_F2": G1 * p0, "R_F3": F3, "g": rho * g * r, "phi2": rho * phi2 * r**2, "phi3": rho * phi3 * r**3},
        4: {"R_F2": G1 * p0, "R_F3": F3, "R_F4": F4, "g": rho * g * r, "phi2": rho * phi2 * r**2,
            "phi3": rho * phi3 * r**3, "phi4": rho * phi4 * r**4, "drho": 0.0},   # pointwise: before the IBP
    }
    assert abs(coeffs[1]) < 1e-12 * max(abs(c) for c in coeffs)
    for k in (2, 3, 4):
        mine = float(local.local_density(k, A, x, n, weights[k]))
        assert abs(mine - coeffs[k]) < 1e-9 * max(abs(coeffs[k]), 1.0), (k, mine, coeffs[k])


def test_pressure_work_vector_satisfies_piola():
    """div Omega_k = (J - 1)_k for a polynomial displacement (central differences, exact for cubics)."""
    C = RNG.normal(size=(3, 3, 3))                                 # xi_i = a_i + L_ij x_j + C_ijk x_j x_k
    L = RNG.normal(size=(3, 3))
    a0 = RNG.normal(size=3)

    def xi(X):
        return a0 + L @ X + np.einsum("ijk,j,k->i", C, X, X)

    def grad(X):
        return L + np.einsum("ijk,k->ij", C, X) + np.einsum("ikj,k->ij", C, X)

    def omega(X, k):
        A, v = grad(X), xi(X)
        if k == 2:
            return 0.5 * (v * np.trace(A) - A @ v)
        cof = np.linalg.det(A) * np.linalg.inv(A).T
        return cof.T @ v / 3

    X0 = RNG.normal(size=3)
    h = 1e-3
    for k in (2, 3):
        div = sum((omega(X0 + h * e, k)[i] - omega(X0 - h * e, k)[i]) / (2 * h)
                  for i, e in enumerate(np.eye(3)))
        A = grad(X0)
        t1, t2, t3 = np.trace(A), np.trace(A @ A), np.trace(A @ A @ A)
        target = 0.5 * (t1**2 - t2) if k == 2 else (t1**3 - 3 * t1 * t2 + 2 * t3) / 6
        assert abs(div - target) < 1e-6 * max(1.0, abs(target))


# ----------------------------------------------------------------------
# an analytic star with polynomial mode fields
# ----------------------------------------------------------------------
# rho0 = (1 - r^2)^4 on R = 1 (rho, rho', rho'', rho''' vanish at the surface: no surface layers);
# mode n: xi = C_Y [s_n(r^2) (x.B.x) x + 2 q_n(r^2) B x], i.e. h = r q, f = r (2 q + r^2 s).
MODES = [((1.0, 0.3), (0.7, 0.0)), ((0.5, -1.0), (-1.2, 1.0)), ((-0.3, 0.8), (0.4, -0.9))]   # (q coeffs, s coeffs) in r^2


def _poly_r2(c, r):
    return sum(ci * r**(2 * i) for i, ci in enumerate(c))


def _dpoly_r2(c, r):
    return sum(2 * i * ci * r**(2 * i - 1) for i, ci in enumerate(c) if i)


@functools.lru_cache(maxsize=None)
def analytic_star(n_int: int = 150, gauss: int = 6):
    """RadialData of the analytic star (pressure and Gamma1 are arbitrary smooth profiles)."""
    t, w = np.polynomial.legendre.leggauss(gauss)
    edges = np.linspace(0, 1, n_int + 1)
    r = (0.5 * (edges[1:, None] - edges[:-1, None]) * t + 0.5 * (edges[1:, None] + edges[:-1, None])).ravel()
    wr = (0.5 * (edges[1:, None] - edges[:-1, None]) * w).ravel()
    rho = (1 - r**2)**4
    drho = -8 * r * (1 - r**2)**3
    # M_r = 4 pi int s^2 (1 - s^2)^4 ds, exactly
    poly = np.polynomial.Polynomial([1, 0, -1])**4 * np.polynomial.Polynomial([0, 0, 1])
    Mr = 4 * np.pi * poly.integ()(r)
    f, h, df, dh = [], [], [], []
    for qc, sc in MODES:
        q, s, dq, ds = _poly_r2(qc, r), _poly_r2(sc, r), _dpoly_r2(qc, r), _dpoly_r2(sc, r)
        h.append(r * q)
        dh.append(q + r * dq)
        f.append(r * (2 * q + r**2 * s))
        df.append(2 * q + 3 * r**2 * s + r * (2 * dq + r**2 * ds))
    f, h, df, dh = map(np.array, (f, h, df, dh))
    factors = np.stack([df, dh, f / r, h / r])
    R = 1.0
    end = []
    for qc, sc in MODES:
        q, s, dq, ds = _poly_r2(qc, R), _poly_r2(sc, R), _dpoly_r2(qc, R), _dpoly_r2(sc, R)
        end.append([2 * q + 3 * s + 2 * dq + ds, q + dq, 2 * q + s, q])
    surface = dict(R=R, rho=0.0, drho=0.0, factors=np.array(end).T[:, :, None])
    zero = np.zeros_like(r)
    return RadialData(r=r, w=wr * r**2, rho=rho, drho=drho, pressure=(1 - r**2)**5 + 0.1, gamma1=zero + 5 / 3,
                      dgamma1=zero + 0.2, d2gamma1=zero - 0.1, gravity=Mr / r**2, As=zero, f=f, h=h,
                      factors=factors, surface=surface, n_pg=np.arange(len(MODES)), omega=np.ones(len(MODES)))


def test_rho_second_derivative_integration_by_parts():
    """The order-4 background-gravity couplings (rho'' integrated by parts, with the surface
    term) equal the direct quadrature of the local density with rho'' itself."""
    import dataclasses
    base = analytic_star()
    r = base.r
    rho, drho = (1.2 - r**2)**4, -8 * r * (1.2 - r**2)**3                 # rho(R), rho'(R) != 0
    rho2 = -8 * (1.2 - r**2)**3 + 48 * r**2 * (1.2 - r**2)**2
    data = dataclasses.replace(base, rho=rho, drho=drho,
                               surface=dict(base.surface, rho=0.2**4, drho=-8 * 0.2**3))
    parts = local.local_couplings(4, data)
    a = parts["gravity"][0] + parts["gravity_drho"][0]
    b = parts["gravity"][1] + parts["gravity_drho"][1]
    g = data.gravity
    phi2 = 4 * np.pi * rho - 2 * g / r
    phi3 = 4 * np.pi * drho - 2 * phi2 / r + 2 * g / r**2
    phi4 = 4 * np.pi * rho2 - 2 * phi3 / r + 4 * phi2 / r**2 - 4 * g / r**3
    weights = {"R_F2": 0.0, "R_F3": 0.0, "R_F4": 0.0, "g": rho * g * r, "phi2": rho * phi2 * r**2,
               "phi3": rho * phi3 * r**3, "phi4": rho * phi4 * r**4, "drho": 0.0}
    from bintides.matching.angular import mode_matrices, mode_vectors
    q = sphere_quadrature(local.ANGULAR_DEGREE)
    M = mode_matrices(q.n)
    v = np.zeros((4, 5, q.size, 3))
    v[2:] = mode_vectors(q.n)
    for trial in range(2):
        u = np.random.default_rng(trial).normal(size=(len(MODES), 5))
        A = np.einsum("na,tnr,takij->rkij", u, data.factors, M)
        x = np.einsum("na,tnr,taki->rki", u, data.factors, v)
        w = {k: np.broadcast_to(np.asarray(val), r.shape)[:, None] for k, val in weights.items()}
        direct = np.einsum("rk,r,k->", local.local_density(4, A, x, q.n.T[None], w), data.w, q.w)
        assert abs(quartic_energy(a, b, u) / direct - 1) < 1e-10


# ----------------------------------------------------------------------
# strong-form Eulerian self-gravity of the analytic star
# ----------------------------------------------------------------------
def _field(X, u):
    """xi(X) and grad xi(X) of the analytic modes at (complex) Cartesian points X (..., 3)."""
    r2 = np.einsum("...i,...i->...", X, X)
    xi = np.zeros(X.shape, dtype=complex)
    grad = np.zeros(X.shape + (3,), dtype=complex)
    for (qc, sc), un in zip(MODES, u):
        B = np.tensordot(np.asarray(un, dtype=float), BASIS, axes=1)
        q = sum(c * r2**i for i, c in enumerate(qc))
        s_ = sum(c * r2**i for i, c in enumerate(sc))
        dq = sum(i * c * r2**(i - 1) for i, c in enumerate(qc) if i)
        ds = sum(i * c * r2**(i - 1) for i, c in enumerate(sc) if i)
        Bx = np.einsum("ij,...j->...i", B, X)
        xBx = np.einsum("...i,...i->...", X, Bx)
        xi += C_Y * (s_[..., None] * xBx[..., None] * X + 2 * q[..., None] * Bx)
        grad += C_Y * (2 * ds[..., None, None] * xBx[..., None, None] * X[..., :, None] * X[..., None, :]
                       + 2 * s_[..., None, None] * X[..., :, None] * Bx[..., None, :]
                       + s_[..., None, None] * xBx[..., None, None] * np.eye(3)
                       + 4 * dq[..., None, None] * Bx[..., :, None] * X[..., None, :]
                       + 2 * q[..., None, None] * B)
    return xi, grad


def _eulerian_density_jets(u, points, order=3, radius=0.02, K=24):
    """Taylor coefficients delta rho_1..order of rho(x; eps) = rho0(X)/J(X), X + eps xi(X) = x."""
    eps = radius * np.exp(2j * np.pi * np.arange(K) / K)
    x = points.astype(complex)
    out = np.zeros((order,) + points.shape[:-1])
    acc = np.zeros((K,) + points.shape[:-1], dtype=complex)
    for k, e in enumerate(eps):
        X = x.copy()
        for _ in range(60):                                       # fixed point: contraction ~ |eps grad xi|
            X_new = x - e * _field(X, u)[0]
            if np.max(np.abs(X_new - X)) < 1e-15:
                X = X_new
                break
            X = X_new
        _, grad = _field(X, u)
        J = np.linalg.det(np.eye(3) + e * grad)
        r2 = np.einsum("...i,...i->...", X, X)
        acc[k] = (1 - r2)**4 / J
    for j in range(1, order + 1):
        out[j - 1] = np.real(np.mean(acc * eps[:, None, None]**(-j) if acc.ndim == 3 else acc * eps**(-j), axis=0))
    return out


def _multipoles(vals, L, r, q):
    """rho_LM(r) / r^L on the radial points, for M = 0..2L, from values (n_r, K) on the sphere nodes."""
    YL = harmonic_derivatives(L, 0, q.n)[0]                          # (2L+1, K)
    return np.einsum("rk,mk,k->mr", vals, YL, q.w) / r**L


def _green(P_vals, L, r, wr):
    """Phi_LM(r) from P = rho_LM / r^L (exact polynomials in r: Legendre fit on [0, 1], integrate)."""
    from numpy.polynomial import Legendre, Polynomial

    def mono(m):
        return Legendre.cast(Polynomial([0] * m + [1]), domain=[0, 1])

    out = []
    for P in P_vals:
        poly = Legendre.fit(r, P, 28, domain=[0, 1])
        inner = (poly * mono(2 * L + 2)).integ(lbnd=0)                      # int_0^r P s^{2L+2} ds
        outer = (poly * mono(1)).integ(lbnd=0)                               # int_0^r P s ds
        out.append(-(4 * np.pi / (2 * L + 1)) * (inner(r) / r**(L + 1) + r**L * (outer(1.0) - outer(r))))
    return np.array(out)


@functools.lru_cache(maxsize=None)
def _galerkin_couplings():
    data = analytic_star()
    sol = poisson.solve_gravity(data, poisson.spline_space(np.linspace(0, 1, 151), stride=1, degree=5))
    return data, {k: poisson.gravity_couplings(k, data, sol) for k in (2, 3, 4)}


@pytest.mark.parametrize("trial", range(2))
def test_galerkin_self_gravity_against_the_strong_eulerian_form(trial):
    data, W = _galerkin_couplings()
    u = np.random.default_rng(100 + trial).normal(size=(len(MODES), 5))
    q = sphere_quadrature(26)
    t, wt = np.polynomial.legendre.leggauss(60)                      # exact for the polynomial integrands
    r, wr = 0.5 * (t + 1), 0.5 * wt
    pts = r[:, None, None] * q.n.T[None]                             # (n_r, K, 3)
    jets = _eulerian_density_jets(u, pts)                            # (3, n_r, K)
    rho_L = {k: {L: _multipoles(jets[k - 1], L, r, q) for L in (0, 2, 4)} for k in (1, 2, 3)}
    phi = {k: {L: _green(rho_L[k][L], L, r, wr) for L in (0, 2, 4)} for k in (1, 2)}

    def pair(k, j, Ls):
        return sum(np.einsum("mr,mr,r->", rho_L[k][L] * r**L, phi[j][L], wr * r**2) for L in Ls)

    W2 = 0.5 * pair(1, 1, (2,))
    W3 = pair(2, 1, (2,))
    W4 = 0.5 * pair(2, 2, (0, 2, 4)) + pair(3, 1, (2,))
    scale = np.abs(rho_L[1][2]).max()
    assert all(np.abs(rho_L[1][L] * r**L).max() < 1e-9 * scale for L in (0, 4))    # linear: L = 2 only (contour roundoff)
    got2 = 0.5 * np.einsum("nm,na,ma->", W[2], u, u)
    got3 = cubic_energy(W[3], u)
    got4 = quartic_energy(W[4][0], W[4][1], u)
    assert abs(got2 / W2 - 1) < 1e-7
    assert abs(got3 / W3 - 1) < 1e-6
    assert abs(got4 / W4 - 1) < 1e-5


# ----------------------------------------------------------------------
# cross-code: the reference package's cubic couplings (Lagrangian form)
# ----------------------------------------------------------------------
REFERENCE = os.path.join(os.path.dirname(__file__), "..", "with_nonlinear_tides")
needs_reference = pytest.mark.skipif(not os.path.isdir(os.path.join(REFERENCE, "binary_tides")),
                                     reason="reference package absent")


def _reference_cubic(modes):
    import sys
    sys.path.insert(0, REFERENCE)
    try:
        from binary_tides.nonlinear_gravity import gravity_couplings
        from binary_tides.nonlinear_pressure import pressure_couplings
    finally:
        sys.path.remove(REFERENCE)
    b = modes.background
    return (pressure_couplings(b.r, b.pressure, b.gamma1, np.zeros_like(b.r), modes.f, modes.h)
            + gravity_couplings(b.r, b.rho, modes.f, modes.h))


def _our_cubic(name, kind):
    from bintides import TidalBody, load_star
    from bintides.matching.profiles import mode_derivatives, mode_functions
    from bintides.matching.radial import refine
    body = TidalBody.from_star(load_star(name), kind=kind)
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    k = sum(local.local_couplings(3, data).values()) + poisson.gravity_couplings(3, data, sol)
    return modes, data, k


@needs_reference
def test_cubic_matches_the_reference_for_a_convective_star():
    modes, _, k = _our_cubic("MAMS0p15Msun", [0, 1, 2])
    ref = _reference_cubic(modes)
    assert np.abs(k - ref).max() < 1e-3 * np.abs(ref).max()
    assert abs(k[0, 0, 0] / -6208.94 - 1) < 2e-4                       # the regression value of the plan


@needs_reference
def test_cubic_differs_from_the_reference_by_the_hydrostatic_residual():
    """The Lagrangian and the evaluated forms differ by int (p0' + rho0 g) n.Omega_3 (THEORY.md II.8)."""
    from scipy.interpolate import CubicSpline
    from bintides.matching.angular import mode_matrices, mode_vectors
    modes, data, k = _our_cubic("MAMS1Msun", [0, 1, 2])
    ref = _reference_cubic(modes)
    b = modes.background
    resid = CubicSpline(b.r, b.pressure)(data.r, 1) + data.rho * data.gravity
    q = sphere_quadrature(local.ANGULAR_DEGREE)
    M = mode_matrices(q.n)
    v = np.zeros((4, 5, q.size, 3))
    v[2:] = mode_vectors(q.n)
    for trial in range(3):
        u = np.random.default_rng(trial).normal(size=(3, 5))
        A = np.einsum("na,tnr,takij->rkij", u, data.factors, M)
        x = np.einsum("na,tnr,taki->rki", u, data.factors, v)
        s = local._scalars(A, x, q.n.T[None])
        n_omega3 = data.r[:, None] * (s["j2"] * s["a"] - s["t1"] * s["nAx"] + s["nA2x"]) / 3
        T = np.einsum("rk,r,k->", n_omega3 * resid[:, None], data.w, q.w)
        gap = cubic_energy(ref, u) - cubic_energy(k, u)
        assert abs(gap - T) < 0.02 * abs(T) + 2e-3 * abs(cubic_energy(k, u))

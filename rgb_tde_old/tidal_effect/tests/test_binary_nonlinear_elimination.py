"""Milestone M10: fields of any degree, GYRE l = 0, 4 gates, and the eliminated fast second-order flow."""

import os

import numpy as np
import pytest

from bintides import TidalBody, load_star
from bintides.invariants import quartic_energy
from bintides.matching import elimination, local, poisson
from bintides.matching.angular import mode_matrices, mode_vectors, sphere_quadrature
from bintides.matching.degree import degree_fields, load_degree_modes
from bintides.matching.profiles import mode_derivatives, mode_functions
from bintides.matching.radial import refine
from bintides.matching.second_order import functional_stiffness

NEW = os.path.join(os.path.dirname(__file__), "..", "..", "results", "gyre_results", "mams")
needs_new = pytest.mark.skipif(not os.path.isfile(os.path.join(NEW, "MAMS1Msun", "summary.l4.h5")),
                               reason="new GYRE l = 0, 2, 4 data absent")


@pytest.fixture(scope="module")
def small():
    body = TidalBody.from_star(load_star("MAMS1Msun", star_dir=NEW), kind=[-10, -1, 0, 2])
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    return modes, data, sol


def test_degree_two_fields_are_the_mode_matrices():
    q = sphere_quadrature(20)
    M, v = degree_fields(2, q.n)
    assert np.abs(M - mode_matrices(q.n)).max() < 1e-14
    assert np.abs(v[2:] - mode_vectors(q.n)).max() < 1e-15 and not np.any(v[:2])


@needs_new
def test_generic_stiffness_equals_the_l2_path(small):
    _, data, sol = small
    K2 = sum(functional_stiffness(data, sol).values())
    assert np.abs(elimination.degree_stiffness(2, data, sol) - K2).max() < 1e-12 * np.abs(K2).max()


@needs_new
@pytest.mark.parametrize("L,orders,p_tol", [(0, [1, 2, 3, 5, 10, 20], 1.5e-3), (4, [-5, -1, 0, 2, 5, 10], 5e-4)])
def test_gyre_modes_of_other_degrees_pass_the_second_order_gate(L, orders, p_tol):
    modes, derivs = load_degree_modes(NEW, "MAMS1Msun", L, orders)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    K = elimination.degree_stiffness(L, data, sol)
    err = np.diag(K) / modes.omega**2 - 1
    p = modes.n_pg >= 2 if L else modes.n_pg >= 1
    assert np.abs(err[p]).max() < p_tol
    assert np.abs(err).max() < 3e-2                     # g modes: the A_s mismatch of THEORY.md II.11


@needs_new
def test_flow_stiffness_is_positive_and_the_cross_term_is_its_derivative(small):
    """F . c equals 3 L3(xi, xi, eta_c) (local part) by direct quadrature, for random u and c."""
    modes, data, sol = small
    space = poisson.spline_space(modes.background.r, 6, 5)
    rng = np.random.default_rng(0)
    q = sphere_quadrature(elimination.ANGULAR_DEGREE)
    M2, v2 = degree_fields(2, q.n)
    u = rng.normal(size=(data.n_modes, 5))
    A = np.einsum("na,tnr,takij->rkij", u, data.factors, M2)
    x = np.einsum("na,tnr,taki->rki", u, data.factors, v2)
    W3 = {name: sum(parts.values())[:, None] for name, parts in local.radial_weights(3, data).items()}
    C = poisson.coupling_tensors()
    for L in (0, 2, 4):
        m = elimination.response_matrices(data, sol, space, L)
        assert m["min_eigenvalue"] > 0
        # local-only cross term: rebuild F without self-gravity
        Re = elimination._gradient_basis(L, space, data.r)
        Zt = (data.factors[:, :, None, None, :] * data.factors[None, None]).reshape(16 * data.n_modes**2, -1)
        tabs = elimination.cross_tables(L)
        F = 0
        for name, parts in local.radial_weights(3, data).items():
            I = (Zt * data.w * sum(parts.values())) @ Re.reshape(4 * Re.shape[1], -1).T
            I = I.reshape(4, data.n_modes, 4, data.n_modes, 4, Re.shape[1])
            F = F + 3 * np.einsum("anbmsk,abs->knm", I, tabs[name])
        cvec = rng.normal(size=(Re.shape[1], 2 * L + 1))
        predicted = np.einsum("knm,na,mb,Mab,kM->", F, u, u, C[L], cvec)
        ML, vL = degree_fields(L, q.n)
        A2 = np.einsum("kM,skr,sMxij->rxij", cvec, Re, ML)
        x2 = np.einsum("kM,skr,sMxi->rxi", cvec, Re, vL)
        nh = q.n.T[None]
        P = lambda h: local.local_density(3, A + h * A2, x + h * x2, nh, W3)
        # P(h) is a holomorphic cubic polynomial in the flow amplitude.  The
        # former exact-in-arithmetic five-point stencil subtracted four O(1)
        # energies to isolate this O(h) coefficient, losing the comparison at
        # the current native-slope scale.  A complex step differentiates the
        # same unassembled local density without that cancellation:
        # Im P(i h)/h = P'(0) - h^2 P'''(0)/6.  The two steps verify that the
        # cubic truncation term is negligible while retaining the explicit
        # factor 3 in F above.
        def direct_derivative(step):
            return np.einsum("rk,r,k->", np.imag(P(1j * step)) / step, data.w, q.w)
        direct = direct_derivative(1e-20)
        assert abs(direct - direct_derivative(1e-16)) < 1e-12 * abs(direct)
        assert abs(predicted - direct) < 1e-9 * abs(direct)


@needs_new
def test_elimination_lowers_the_quartic_and_relieves_the_g_modes(small):
    modes, data, sol = small
    (a, b), info = elimination.eliminated_quartic(data, sol, background_r=modes.background.r)
    (a0, b0), _ = elimination.eliminated_quartic(data, sol, background_r=modes.background.r, margin=0.0)
    parts = local.local_couplings(4, data)
    W = poisson.gravity_couplings(4, data, sol)
    A = sum(p[0] for p in parts.values()) + W[0]
    rng = np.random.default_rng(1)
    for _ in range(5):
        u = rng.normal(size=(data.n_modes, 5))
        d, d0 = quartic_energy(a, b, u), quartic_energy(a0, b0, u)
        assert d <= 1e-12 * abs(d0) and d0 <= d + 1e-12 * abs(d0)        # sums of squares, nested
    g10, p2 = list(modes.n_pg).index(-10), list(modes.n_pg).index(2)
    assert (A[g10, g10, g10, g10] + a[g10, g10, g10, g10]) < 2e-3 * A[g10, g10, g10, g10]
    assert abs(a[p2, p2, p2, p2]) < 1e-3 * A[p2, p2, p2, p2]               # p modes are not slaved

"""Coefficient matching, milestone M1: angular machinery, assembly, self-gravity, and the K2 gate.

Run on MAMS1Msun with f, g1, p1 (and the full -10..10 set for the gate).
"""

import itertools
import os
from dataclasses import replace

import numpy as np
import pytest

from bintides import TidalBody, load_star
from bintides.invariants import cubic_energy, quartic_energy
from bintides.matching import local, poisson
from bintides.matching.angular import (harmonic_derivatives, harmonics, mode_matrices, mode_vectors,
                                       sphere_quadrature)
from bintides.matching.profiles import mode_derivatives, mode_functions
from bintides.matching.radial import refine
from bintides.matching.second_order import interface_stiffness, mode_gate, variational_stiffness

STAR = "MAMS1Msun"


@pytest.fixture(scope="module")
def three():
    body = TidalBody.from_star(load_star(STAR), kind=[-1, 0, 1])
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    return modes, derivs, data, sol


# ----------------------------------------------------------------------
# angular machinery
# ----------------------------------------------------------------------
def test_harmonics_are_orthonormal_and_l2_is_the_stf_basis():
    q = sphere_quadrature(20)
    for L in (0, 2, 4):
        Y = harmonic_derivatives(L, 0, q.n)[0]
        assert np.allclose(np.einsum("mk,lk,k->ml", Y, Y, q.w), np.eye(2 * L + 1), atol=1e-13)
    assert np.allclose(harmonic_derivatives(2, 0, q.n)[0], harmonics(q.n)[0], atol=1e-15)


@pytest.mark.parametrize("L,j,M", [(2, 1, 3), (2, 2, 1), (2, 3, 4), (4, 2, 8), (4, 3, 5), (0, 3, 0)])
def test_harmonic_derivatives_match_finite_differences(L, j, M):
    rng = np.random.default_rng(10 * L + j)
    psi = [lambda r: np.sin(1.3 * r) + r**3, lambda r: 1.3 * np.cos(1.3 * r) + 3 * r**2,
           lambda r: -1.69 * np.sin(1.3 * r) + 6 * r, lambda r: -2.197 * np.cos(1.3 * r) + 6]

    def field(x):
        r = np.linalg.norm(x)
        return psi[0](r) * harmonic_derivatives(L, 0, (x / r)[:, None])[0][M, 0]

    def deriv(x, idx, h=2e-3):
        if not idx:
            return field(x)
        e = np.zeros(3)
        e[idx[0]] = h
        return (deriv(x + e, idx[1:]) - deriv(x - e, idx[1:])) / (2 * h)

    x0 = rng.normal(size=3)
    r0 = np.linalg.norm(x0)
    E = harmonic_derivatives(L, j, (x0 / r0)[:, None])
    exact = sum(psi[i](r0) * r0**(i - j) * E[i, M, 0] for i in range(j + 1))
    fd = np.zeros((3,) * j)
    for idx in itertools.product(range(3), repeat=j):
        fd[idx] = deriv(x0, idx)
    assert np.abs(exact - fd).max() < 2e-4 * np.abs(fd).max()
    for perm in itertools.permutations(range(j)):                 # derivatives commute
        assert np.allclose(exact, exact.transpose(perm), atol=1e-12 * np.abs(exact).max())


@pytest.mark.parametrize("order", [2, 3])
def test_angular_tables_are_invariant_and_symmetric(order):
    tables, residual = local.angular_tables(order)
    assert max(residual.values()) < 1e-12
    # direct evaluation of an unsorted type tuple equals the permuted sorted one
    q = sphere_quadrature(local.ANGULAR_DEGREE)
    M = mode_matrices(q.n)
    v = np.zeros((4, 5, q.size, 3))
    v[2:] = mode_vectors(q.n)
    types = (3, 0, 2)[:order]
    comps = (1, 4, 2)[:order]
    z = [(M[t, a], v[t, a]) for t, a in zip(types, comps)]
    from math import factorial
    total = 0.0
    for eps in itertools.product((1.0, -1.0), repeat=order - 1):
        c = (1.0,) + eps
        A = sum(ci * zi[0] for ci, zi in zip(c, z))
        x = sum(ci * zi[1] for ci, zi in zip(c, z))
        vals = local.FORMS[order](local._scalars(A, x, q.n.T))
        total = total + np.prod(eps) * vals["g"]
    direct = np.dot(total, q.w) / (factorial(order) * 2 ** (order - 1))
    S = local._structures(order)
    rebuilt = np.einsum("s,s...->...", tables["g"][types], S)[comps]
    assert abs(direct - rebuilt) < 1e-13 * max(1.0, abs(direct))


@pytest.mark.parametrize("order", [2, 3, 4])
def test_assembled_couplings_reproduce_the_local_energy(three, order):
    """V_k(u) from the coupling arrays equals the direct quadrature of the local density."""
    modes, derivs, data, _ = three
    parts = local.local_couplings(order, data)
    q = sphere_quadrature(local.ANGULAR_DEGREE)
    M = mode_matrices(q.n)                                          # (4, 5, K, 3, 3)
    v = np.zeros((4, 5, q.size, 3))
    v[2:] = mode_vectors(q.n)
    weights = local.radial_weights(order, data)
    rng = np.random.default_rng(order)
    u = rng.normal(size=(data.n_modes, 5))
    A = np.einsum("na,tnr,takij->rkij", u, data.factors, M)
    x = np.einsum("na,tnr,taki->rki", u, data.factors, v)
    for part in ("pressure", "gravity"):
        w = {name: (ws.get(part, 0.0) * np.ones_like(data.r))[:, None] for name, ws in weights.items()}
        dens = local.local_density(order, A, x, q.n.T[None], w)
        direct = np.einsum("rk,r,k->", dens, data.w, q.w)
        c = parts[part]
        if order == 2:
            via = 0.5 * np.einsum("nm,na,ma->", c, u, u)
        elif order == 3:
            via = cubic_energy(c, u)
        else:
            via = quartic_energy(c[0], c[1], u)
        assert abs(via - direct) < 1e-11 * max(abs(direct), 1e-300)


# ----------------------------------------------------------------------
# radial quadrature and self-gravity
# ----------------------------------------------------------------------
def test_refined_quadrature_mass_and_unit_inertia(three):
    modes, derivs, data, _ = three
    b = modes.background
    mass = np.sum(data.w * 4 * np.pi * data.rho)
    fine = refine(modes, derivs, "trapezoid", 16)
    assert abs(mass - np.sum(fine.w * 4 * np.pi * fine.rho)) < 1e-7          # converged quadrature
    # GYRE's density integrates to 1.2e-4 less than M_r(R): a property of the MESA data
    assert abs(mass / b.mass - 1) < 3e-4
    inertia = np.einsum("r,nr,mr->nm", data.w * data.rho, data.f, data.f) \
        + 6 * np.einsum("r,nr,mr->nm", data.w * data.rho, data.h, data.h)
    # GYRE's eigenfunctions are orthonormal in its own discretisation; against the density
    # data they are so to ~6e-4 (g1-p1), the same level as the mass mismatch above
    assert np.abs(np.diag(inertia) - 1).max() < 5e-5
    assert np.abs(inertia - np.diag(np.diag(inertia))).max() < 1e-3


def test_galerkin_self_gravity_matches_the_integral_potential(three):
    """W2 from the spline Poisson solve vs the A/B integrals on a 16x trapezoid grid."""
    modes, derivs, data, sol = three
    from bintides.matching.profiles import _cumulative_trapezoid
    fine = refine(modes, derivs, "trapezoid", 16)
    r, rho, f, h = fine.r, fine.rho, fine.f, fine.h
    rs = np.where(r > 0, r, 1.0)
    A = _cumulative_trapezoid(rho * r**3 * (2 * f + 6 * h), r)
    integ = np.where(r > 0, rho * (6 * h - 3 * f) / rs**2, 0.0)
    B = _cumulative_trapezoid(integ[..., ::-1], -r[::-1])[..., ::-1]
    A3 = np.where(r > 0, A / rs**3, 0.0)
    phi = -(4 * np.pi / 5) * (A3 + r**2 * B)
    dphi = -4 * np.pi * rho * f - (4 * np.pi / 5) * (2 * r * B - 3 * np.where(r > 0, A3 / rs, 0.0))
    W = np.einsum("r,nr,mr->nm", fine.w * rho, f, dphi) + 6 * np.einsum("r,nr,mr->nm", fine.w * rho, h,
                                                                       np.where(r > 0, phi / rs, 0.0))
    W = 0.5 * (W + W.T)
    KW = poisson.gravity_couplings(2, data, sol)
    w2 = modes.omega**2
    assert np.abs((KW - W) / np.sqrt(np.outer(w2, w2))).max() < 1e-5


def test_galerkin_converges_from_above(three):
    """The Galerkin self-energy is a minimum over the spline space: refining lowers it."""
    modes, _, data, _ = three
    coarse = poisson.solve_gravity(data, poisson.spline_space(modes.background.r, stride=12, degree=3))
    fine = poisson.solve_gravity(data, poisson.spline_space(modes.background.r, stride=3, degree=5))
    Wc = np.diag(poisson.gravity_couplings(2, data, coarse))
    Wf = np.diag(poisson.gravity_couplings(2, data, fine))
    assert np.all(Wf <= Wc + 1e-14 * np.abs(Wc))


def test_interface_buoyancy_uses_the_two_material_sides(three):
    """A density jump supplies its analytic Rayleigh boundary contribution."""
    _, _, data, sol = three
    inner = np.array([2.0, -3.0, 5.0])
    outer = np.array([7.0, 11.0, -13.0])
    jump = dict(r=0.4, gravity=1.7, rho_inner=9.0, rho_outer=2.0,
                f_inner=inner, f_outer=outer)
    jumped = replace(data, interfaces=(jump,))
    expected = jump["r"]**2 * jump["gravity"] * (
        jump["rho_inner"] * np.outer(inner, inner) - jump["rho_outer"] * np.outer(outer, outer))
    assert np.allclose(interface_stiffness(jumped), expected)
    assert np.allclose(interface_stiffness(replace(data, interfaces=())), 0)
    assert np.allclose(variational_stiffness(jumped, sol) - variational_stiffness(replace(data, interfaces=()), sol),
                       expected)

    # The physical displacement is continuous, while the density drops
    # outwards.  Its interface contribution is positive semidefinite.
    stable = dict(jump, rho_inner=5.0, rho_outer=2.0, f_inner=inner, f_outer=inner)
    stable_data = replace(data, interfaces=(stable,))
    stable_expected = stable["r"]**2 * stable["gravity"] * (stable["rho_inner"] - stable["rho_outer"]) \
        * np.outer(inner, inner)
    assert np.allclose(interface_stiffness(stable_data), stable_expected)
    assert np.linalg.eigvalsh(interface_stiffness(stable_data)).min() >= -1e-13

    picked = jumped.subset([0, 2])
    assert np.allclose(interface_stiffness(picked), expected[np.ix_([0, 2], [0, 2])])


def test_refinement_retains_both_sides_of_density_interfaces():
    """Duplicate GYRE radii represent material interfaces, not zero-weight noise."""
    body = TidalBody.from_star(load_star("MAMS1p6Msun"), kind=[-18, 4])
    modes = mode_functions(body)
    data = refine(modes, mode_derivatives(modes))
    assert len(data.interfaces) == len(modes.background.interfaces) == 4
    for entry, i in zip(data.interfaces, modes.background.interfaces):
        assert entry["r"] == modes.background.r[i]
        assert entry["rho_inner"] == modes.background.rho[i]
        assert entry["rho_outer"] == modes.background.rho[i + 1]
        assert np.array_equal(entry["f_inner"], modes.f[:, i])
        assert np.array_equal(entry["f_outer"], modes.f[:, i + 1])


def test_interface_term_recovers_the_mams1p4_p4_rayleigh_energy():
    """The known material jump, rather than a gate relaxation, fixes this mode."""
    body = TidalBody.from_star(load_star("MAMS1p4Msun"), kind=[4])
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    old = variational_stiffness(replace(data, interfaces=()), sol)[0, 0] / modes.omega[0]**2 - 1
    corrected = variational_stiffness(data, sol)[0, 0] / modes.omega[0]**2 - 1
    assert old < -0.3
    assert abs(corrected) < 1e-3


# ----------------------------------------------------------------------
# the second-order gate
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def gate():
    body = TidalBody.from_star(load_star(STAR), kind=list(range(-10, 11)))
    modes = mode_functions(body)
    return mode_gate(modes, mode_derivatives(modes))


def test_variational_form_reproduces_the_eigenfrequencies(gate):
    assert np.abs(gate.variational_error).max() < 1.5e-3


def test_functional_form_deviation_includes_the_structural_buoyancy_contribution(gate):
    excess = gate.functional_error - gate.variational_error
    # The smooth structural contribution uses a spline density derivative;
    # pressure and enclosed-mass interpolation residuals also remain.
    assert np.abs(excess - gate.predicted_mismatch).max() < 4e-3
    p = gate.n_pg >= 2
    assert np.abs(gate.functional_error[p]).max() < 5e-4
    assert np.abs(gate.functional_error).max() < 3e-2


# ----------------------------------------------------------------------
# cross-code: one multiplet against the reference package (Lagrangian form + pair kernel)
# ----------------------------------------------------------------------
REFERENCE = os.path.join(os.path.dirname(__file__), "..", "with_nonlinear_tides")


@pytest.mark.skipif(not os.path.isdir(os.path.join(REFERENCE, "binary_tides")), reason="reference package absent")
def test_single_multiplet_quartic_matches_the_reference():
    import sys
    sys.path.insert(0, REFERENCE)
    try:
        from binary_tides.quartic_matching import gravity_self_coupling, pressure_self_coupling
    finally:
        sys.path.remove(REFERENCE)
    body = TidalBody.from_star(load_star(STAR), kind=[0])
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    data = refine(modes, derivs)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r))
    parts = local.local_couplings(4, data)
    a = {k: float(v[0].ravel()[0]) for k, v in parts.items()}
    W = float(poisson.gravity_couplings(4, data, sol)[0].ravel()[0])
    b = modes.background
    zero = np.zeros_like(b.r)
    kp = pressure_self_coupling(b.r, b.pressure, b.gamma1, zero, zero, modes.f[0], modes.h[0])
    kg = gravity_self_coupling(b.r, b.rho, modes.f[0], modes.h[0])
    assert abs(a["pressure"] / kp - 1) < 2e-5
    assert abs((a["gravity"] + a["gravity_drho"] + W) / kg - 1) < 1e-3

r"""Physics tests for the orbit and tidal-field backends.

Each test checks an identity that holds for a reason statable in one sentence,
so a failure names the broken idea rather than a number. Several of these are
things the published implementation cannot satisfy by construction, and they are
marked as such.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde.backends import kerr, newtonian  # noqa: E402
from pertde.backends.kerr import GeodesicError  # noqa: E402
from pertde.response import causal_weights  # noqa: E402


# ----------------------------------------------------------------------
# Newtonian orbit
# ----------------------------------------------------------------------
def test_conic_section():
    r"""A parabola obeys :math:`R=2R_p/(1+\cos\Phi)` exactly."""
    o = newtonian.orbit(Rp=17.0, N=1001)
    assert np.allclose(o.R, 2 * 17.0 / (1 + np.cos(o.Phi)), rtol=1e-12)


def test_marginally_bound():
    r"""Specific orbital energy :math:`\tfrac12 v^2 - 1/R` vanishes."""
    o = newtonian.orbit(Rp=17.0, N=1001)
    v2 = o.Rdot**2 + (o.R * o.phidot) ** 2
    assert np.max(np.abs(0.5 * v2 - 1.0 / o.R)) / (1.0 / o.Rp) < 1e-12


def test_angular_momentum_conserved():
    o = newtonian.orbit(Rp=17.0, N=1001)
    L = o.R**2 * o.phidot
    assert np.std(L) / np.mean(L) < 1e-12
    assert np.isclose(np.mean(L), np.sqrt(2 * 17.0), rtol=1e-10)


def test_newtonian_backend_refuses_relativistic_parameters():
    """Silently ignoring a parameter is how the published code mis-solves E != 1."""
    for kw in (dict(spin=0.5), dict(energy=0.99), dict(carter=1.0)):
        with pytest.raises(ValueError):
            newtonian.orbit(Rp=17.0, N=101, **kw)


# ----------------------------------------------------------------------
# Kerr orbit
# ----------------------------------------------------------------------
@pytest.mark.parametrize("spin", [-0.99, -0.5, 0.0, 0.5, 0.99])
def test_pericentre_is_exact(spin):
    """The turning point is hit exactly, with no epsilon offset.

    The published code starts at ``Rp*(1+1e-6)`` because its radial equation
    stalls at the turning point. The substitution ``r = Rp + u**2`` removes the
    need, so the minimum sampled radius is ``Rp`` to round-off.
    """
    o = kerr.orbit(Rp=8.0, N=1001, spin=spin)
    assert abs(o.R.min() - 8.0) < 1e-12


@pytest.mark.parametrize("spin", [-0.9, 0.0, 0.9])
def test_geodesic_conserves_its_constants(spin):
    r"""Check :math:`\Sigma^2(\dd r/\dd\tau)^2 = \mathcal R(r)` along the solution."""
    o = kerr.orbit(Rp=9.0, N=801, spin=spin)
    Lz = kerr.angular_momentum(9.0, spin)
    coeffs = kerr.radial_potential_coefficients(spin, 1.0, Lz, 0.0)
    R_of_r = kerr._polyval_asc(coeffs, o.R)
    lhs = (o.R**2 * o.Rdot) ** 2
    assert np.max(np.abs(lhs - R_of_r)) / np.max(np.abs(R_of_r)) < 1e-10


def test_kerr_orbit_is_converged():
    """Tightening the integrator must stop changing the answer.

    Referenced by ``test_goldens.py``: it is what licenses attributing the
    ``1e-4`` disagreement with the published code to *its* discretisation.
    """
    ref = kerr.orbit(Rp=15.0, N=801, spin=0.0, rtol=1e-13, atol=1e-14)
    o = kerr.orbit(Rp=15.0, N=801, spin=0.0, rtol=1e-11, atol=1e-12)
    assert np.max(np.abs(o.R / ref.R - 1)) < 1e-12


@pytest.mark.parametrize("N", [800, 801])
def test_grid_is_uniform_for_either_parity(N):
    """No dropped sample and no double-width gap, whatever the parity of N.

    The published code mirrors the outbound branch onto the inbound one, which
    assumes ``t=0`` lies on the grid -- true only for odd ``N``. With its shipped
    default of ``N=1000`` a sample is dropped and a ``2*dt`` gap straddles
    pericentre, exactly where resolution matters most.
    """
    o = kerr.orbit(Rp=8.0, N=N, spin=0.3)
    d = np.diff(o.tau)
    assert o.N == N
    assert np.allclose(d, d[0], rtol=1e-12)


def test_solution_has_the_right_symmetry():
    r""":math:`r` is even about pericentre; :math:`t`, :math:`\phi`, :math:`\psi` are odd."""
    o = kerr.orbit(Rp=8.0, N=1001, spin=0.4)
    n = o.N // 2
    assert np.max(np.abs(o.R[:n][::-1] - o.R[n + 1:])) < 1e-12
    assert np.max(np.abs(o.Phi[:n][::-1] + o.Phi[n + 1:])) < 1e-12
    assert np.max(np.abs(o.Psi[:n][::-1] + o.Psi[n + 1:])) < 1e-12
    assert np.max(np.abs(o.Rdot[:n][::-1] + o.Rdot[n + 1:])) < 1e-12


def test_angular_momentum_newtonian_limit():
    r""":math:`L_z\to\sqrt{2R_p}` as :math:`R_p\to\infty`."""
    for Rp in (1e4, 1e6, 1e8):
        assert abs(kerr.angular_momentum(Rp, 0.0) / np.sqrt(2 * Rp) - 1) < 2.0 / Rp


def test_prograde_has_less_angular_momentum():
    """Frame dragging: a prograde orbit needs less L_z to reach the same pericentre."""
    assert (kerr.angular_momentum(8.0, 0.9)
            < kerr.angular_momentum(8.0, 0.0)
            < kerr.angular_momentum(8.0, -0.9))


@pytest.mark.parametrize("kw,match", [
    (dict(energy=0.99), "marginally bound"),
    (dict(carter=0.5), "equatorial"),
    (dict(spin=1.5), r"\|a\| must be"),
    (dict(Rp=1.5), "horizon"),
])
def test_invalid_parameters_raise(kw, match):
    """Parameters that the backend cannot honour must raise, never be ignored."""
    args = dict(Rp=8.0, N=201)
    args.update(kw)
    with pytest.raises(GeodesicError, match=match):
        kerr.orbit(**args)


# ----------------------------------------------------------------------
# tidal fields
# ----------------------------------------------------------------------
@pytest.mark.parametrize("backend,kw", [
    (newtonian, {}), (kerr, dict(spin=0.0)),
    (kerr, dict(spin=0.7)), (kerr, dict(spin=-0.7)),
])
def test_tidal_field_is_symmetric_and_traceless(backend, kw):
    """True in vacuum for both metrics; in Kerr the cancellation involves the
    relativistic enhancement factor, so it genuinely probes the new physics."""
    o = backend.orbit(Rp=9.0, N=401, **kw)
    f = backend.tidal_field(o)
    assert f.max_asymmetry() == 0.0
    assert f.max_trace() < 1e-13
    f.check()


def test_newtonian_eigenvalues():
    r"""Eigenvalues :math:`(-2,1,1)/R^3`: one stretch, two equal squeezes."""
    o = newtonian.orbit(Rp=9.0, N=201)
    f = newtonian.tidal_field(o)
    assert f.eigenvalue_error() < 1e-12


@pytest.mark.parametrize("spin", [0.0, 0.6, -0.6])
def test_kerr_eigenvalues(spin):
    r"""Eigenvalues :math:`(1-3F,\,1,\,1+3\mathcal K/r^2)` with :math:`F=(r^2+\mathcal K)/r^2`.

    The degeneracy of the two transverse directions, present in the Newtonian
    case, is broken by the orbital angular momentum.
    """
    o = kerr.orbit(Rp=9.0, N=201, spin=spin)
    f = kerr.tidal_field(o)
    Lz = kerr.angular_momentum(9.0, spin)
    K = (Lz - spin) ** 2
    F = (o.R**2 + K) / o.R**2
    want = np.sort(np.stack([1 - 3 * F, np.ones_like(F), 1 + 3 * K / o.R**2], axis=1), axis=1)
    assert f.eigenvalue_error(want) < 1e-12


@pytest.mark.parametrize("Rp", [6.2, 8.0, 10.0, 15.0, 40.0])
def test_exact_relativistic_enhancement(Rp):
    r"""At pericentre, :math:`\mathcal E_{zz}^{\rm rel}/\mathcal E_{zz}^{\rm nwtn}=1+6/(R_p-2)`.

    Parameter-free, and it tests the geodesic solution, the angular-momentum
    formula and the tidal tensor simultaneously against one line of algebra.
    """
    o = kerr.orbit(Rp=Rp, N=1001, spin=0.0)
    n = newtonian.orbit(Rp=Rp, N=1001)
    fk, fn = kerr.tidal_field(o), newtonian.tidal_field(n)
    got = fk.E[2, 2, o.i_pericentre] / fn.E[2, 2, n.i_pericentre]
    assert np.isclose(got, 1 + 6 / (Rp - 2), rtol=1e-12)
    assert np.isclose(kerr.relativistic_enhancement(Rp, 0.0), 1 + 6 / (Rp - 2), rtol=1e-12)


def test_kerr_reduces_to_newtonian_at_large_pericentre():
    """The strongest single test of the relativistic branch."""
    prev = None
    for Rp in (1e2, 1e3, 1e4):
        o = kerr.orbit(Rp=Rp, N=401, spin=0.0)
        n = newtonian.orbit(Rp=Rp, N=401)
        fk, fn = kerr.tidal_field(o), newtonian.tidal_field(n)
        i, j = o.i_pericentre, n.i_pericentre
        excess = abs(fk.E[2, 2, i] / fn.E[2, 2, j] - 1)
        if prev is not None:
            assert excess < prev          # monotonically approaching Newtonian
        prev = excess
    assert prev < 1e-3


@pytest.mark.parametrize("backend,kw", [(newtonian, {}), (kerr, dict(spin=0.5))])
def test_analytic_derivative_matches_finite_differences(backend, kw):
    """``dEdt`` is differentiated by hand; check it against a fine explicit grid."""
    tau = np.linspace(-300.0, 300.0, 40001)
    o = backend.orbit(Rp=10.0, tau=tau, **kw)
    f = backend.tidal_field(o)
    for a, b in ((0, 0), (1, 1), (2, 2), (0, 1)):
        num = np.gradient(f.E[a, b], o.tau)[5:-5]
        ref = np.max(np.abs(f.dEdt[a, b]))
        assert np.max(np.abs(num - f.dEdt[a, b][5:-5])) / ref < 1e-5


# ----------------------------------------------------------------------
# quadrature
# ----------------------------------------------------------------------
def test_causal_weights_are_causal_and_normalised():
    """The mask *is* causality. Losing it gives a smooth, plausible, wrong answer."""
    tau = np.linspace(-3.0, 5.0, 17)
    w = causal_weights(tau)
    assert np.all(np.triu(w, k=1) == 0.0)
    assert np.allclose(w.sum(axis=1), tau - tau[0])


def test_causal_weights_reject_non_uniform_grids():
    with pytest.raises(ValueError, match="uniform"):
        causal_weights(np.array([0.0, 1.0, 3.0]))


# ----------------------------------------------------------------------
# the documented grid convention
# ----------------------------------------------------------------------
def test_default_grid_window_scales_with_N_but_step_does_not():
    """A convergence study in ``N`` measures the window, not the resolution.

    Stated here as an executable fact so nobody has to rediscover it.
    """
    steps, windows = [], []
    for N in (400, 800, 1600):
        t = newtonian.default_grid(17.0, N)
        steps.append(t[1] - t[0])
        windows.append(t.max())
    assert np.allclose(steps, steps[0], rtol=1e-2)          # step is invariant
    assert windows[2] / windows[0] > 3.5                    # window grows with N

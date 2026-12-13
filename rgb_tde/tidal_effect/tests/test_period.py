r"""Tests for the Kerr radial period.

The period is the most numerically delicate quantity in the model: it needs the
roots of a quartic whose leading coefficient :math:`E^2-1` nearly vanishes, and
an integral whose integrand appears singular at both limits. These tests check
each hazard separately, and check the whole against the Kepler limit.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde.backends import kerr  # noqa: E402
from pertde.backends.kerr_period import (  # noqa: E402
    mino_period_closed_form,
    mino_period_quadrature,
    quartic_roots,
    radial_coefficients,
    radial_periods,
)


def _cloud(Rp=8.0, spin=0.0, n=5000, sigma=3e-3, seed=0):
    """A spread of debris-like constants about a marginally bound orbit."""
    Lz0 = kerr.angular_momentum(Rp, spin)
    rng = np.random.default_rng(seed)
    E = 1.0 + rng.normal(0.0, sigma, n)
    Lz = Lz0 + rng.normal(0.0, sigma, n) * Lz0 * 0.1
    return E, Lz, np.zeros(n), Lz0


# ----------------------------------------------------------------------
# roots
# ----------------------------------------------------------------------
def test_roots_satisfy_the_polynomial():
    E, Lz, Q, _ = _cloud()
    bound = E < 1.0
    c = radial_coefficients(0.0, E[bound], Lz[bound], Q[bound])
    _, residual = quartic_roots(c)
    assert np.nanmax(residual) < 1e-14


@pytest.mark.parametrize("sigma", [3e-3, 1e-5, 1e-7])
def test_newton_polishing_matters_near_marginal_binding(sigma):
    r"""The companion matrix divides by :math:`c_4=E^2-1`, which vanishes at :math:`E=1`.

    The weakly bound elements it damages are exactly the ones with the longest
    periods, i.e. the late-time tail of the light curve. Polishing against the
    original polynomial restores the accuracy for a few vectorised operations,
    and the gain grows as the marginal limit is approached.
    """
    E, Lz, Q, _ = _cloud(sigma=sigma)
    bound = E < 1.0
    c = radial_coefficients(0.0, E[bound], Lz[bound], Q[bound])
    _, raw = quartic_roots(c, n_polish=0)
    _, polished = quartic_roots(c, n_polish=3)
    assert np.nanmax(polished) < np.nanmax(raw)
    assert np.nanmax(polished) < 1e-15


def test_roots_are_ordered_descending():
    E, Lz, Q, _ = _cloud()
    res = radial_periods(0.0, E, Lz, Q)
    ok = res.has_turning_point
    r = res.roots[ok]
    assert np.all(np.diff(r, axis=1) <= 0)


# ----------------------------------------------------------------------
# the Mino period, two independent ways
# ----------------------------------------------------------------------
def test_closed_form_matches_quadrature():
    r"""Legendre's elliptic integral against Gauss--Legendre on the regularised integrand.

    Entirely different machinery, so agreement is evidence rather than a
    tautology. The quadrature needs a high node count because a weakly bound
    element has its apocentre at :math:`\sim10^6M` and the integrand spans
    decades -- which is exactly why the closed form is the production path.
    """
    E, Lz, Q, _ = _cloud()
    res = radial_periods(0.0, E, Lz, Q)
    ok = res.has_turning_point
    quad = mino_period_quadrature(E[ok], res.roots[ok], n_quad=2048)
    rel = np.abs(res.Lambda_r[ok] / quad - 1.0)
    assert np.nanmedian(rel) < 1e-10
    assert np.nanpercentile(rel, 99) < 1e-6


def test_closed_form_is_used_for_lambda():
    """Lambda_r must be the closed form exactly, not a quadrature approximation."""
    E, Lz, Q, _ = _cloud()
    res = radial_periods(0.0, E, Lz, Q)
    ok = res.has_turning_point
    cf = mino_period_closed_form(E[ok], res.roots[ok])
    assert np.allclose(res.Lambda_r[ok], cf, rtol=0, atol=0)


# ----------------------------------------------------------------------
# convergence
# ----------------------------------------------------------------------
def test_period_is_converged_at_the_default_quadrature():
    E, Lz, Q, _ = _cloud()
    ref = radial_periods(0.0, E, Lz, Q, n_quad=768)
    got = radial_periods(0.0, E, Lz, Q, n_quad=96)
    m = ref.valid & got.valid
    assert np.max(np.abs(got.T_r[m] / ref.T_r[m] - 1.0)) < 1e-10


def test_chunking_does_not_change_the_answer():
    """Memory management must be invisible in the result."""
    E, Lz, Q, _ = _cloud(n=3000)
    a = radial_periods(0.0, E, Lz, Q, chunk=10_000)
    b = radial_periods(0.0, E, Lz, Q, chunk=137)
    m = a.valid & b.valid
    assert np.array_equal(a.valid, b.valid)
    assert np.allclose(a.T_r[m], b.T_r[m], rtol=1e-14)


# ----------------------------------------------------------------------
# physical limits and classification
# ----------------------------------------------------------------------
def test_kepler_limit_at_large_pericentre():
    r"""For a weakly bound orbit far from the hole, :math:`T_r\to2\pi/(2|\varepsilon|)^{3/2}`."""
    Rp = 5e4
    Lz0 = kerr.angular_momentum(Rp, 0.0)
    eps = np.array([-1e-6, -3e-7, -1e-7])
    E = 1.0 + eps
    res = radial_periods(0.0, E, np.full(3, Lz0), np.zeros(3))
    kepler = 2.0 * np.pi / np.abs(2.0 * eps) ** 1.5
    assert np.all(np.abs(res.T_r / kepler - 1.0) < 2e-3)


def test_unbound_elements_have_no_period():
    E = np.array([1.0, 1.001, 0.999])
    Lz = np.full(3, kerr.angular_momentum(8.0, 0.0))
    res = radial_periods(0.0, E, Lz, np.zeros(3))
    assert not res.bound[0] and not res.bound[1] and res.bound[2]
    assert np.isnan(res.T_r[0]) and np.isnan(res.T_r[1])
    assert np.isfinite(res.T_r[2])


def test_capture_is_reported_separately_from_escape():
    r"""An element with too little angular momentum plunges: bound, but no turning point."""
    Lz_small = np.array([0.5, 1.0, 1.5])          # far below the marginally bound value
    E = np.full(3, 0.999)
    res = radial_periods(0.0, E, Lz_small, np.zeros(3))
    assert np.all(res.bound)                       # E < 1
    assert not res.has_turning_point.any()         # yet swallowed
    assert np.all(np.isnan(res.T_r))


def test_spin_changes_the_period_only_slightly():
    r"""Spin shifts the period, but by far less than it shifts the *disruption*.

    Worth pinning as an expectation rather than a surprise. A debris orbit with
    :math:`E=0.999` has its apocentre thousands of :math:`M` out, so almost the
    whole period is accumulated in the Newtonian regime; only the brief
    pericentre passage is relativistic, and the explicit spin term
    :math:`(aL_z-a^2E)\Lambda_r` is a small correction to
    :math:`\Gamma\Lambda_r`. The measured difference between :math:`a=\pm0.9`
    here is a few parts in :math:`10^4`.

    The consequence matters for interpretation: where spin *does* change a
    fallback curve strongly, the cause is normally capture removing part of the
    debris (see ``test_debris.py``), not the period of what survives.
    """
    E = np.full(4, 0.999)
    pro = radial_periods(0.9, E, np.full(4, kerr.angular_momentum(8.0, 0.9)),
                         np.zeros(4)).T_r[0]
    ret = radial_periods(-0.9, E, np.full(4, kerr.angular_momentum(8.0, -0.9)),
                         np.zeros(4)).T_r[0]
    rel = abs(pro / ret - 1.0)
    assert 1e-6 < rel < 1e-2, f"expected a small but non-zero shift, got {rel:.2e}"


def test_empty_input_is_handled():
    res = radial_periods(0.0, np.array([]), np.array([]), np.array([]))
    assert res.T_r.size == 0

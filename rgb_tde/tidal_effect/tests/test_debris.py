r"""Tests for stage two: sampling, displacement, and the perturbed constants.

Includes a regression test for a bug found while writing this module -- an
``np.empty`` where ``np.zeros`` belonged, which left the never-assigned
components of the mode-amplitude tensor holding whatever was in memory. It
produced debris positions of thousands of stellar radii, results that changed
between runs, and no error of any kind. See
:func:`test_mode_amplitudes_at_tau_are_deterministic`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde import (  # noqa: E402
    Star,
    UnitSystem,
    find_disruption,
    quadrupole,
    threshold_energy,
    tidal_energy,
)
from pertde.backends import kerr, newtonian  # noqa: E402
from pertde.backends import kerr_geometry as kg  # noqa: E402
from pertde.debris import Fate, compute_debris, displacement_field, sample_star  # noqa: E402
from pertde.disruption import Disruption  # noqa: E402
from pertde.response import mode_amplitudes  # noqa: E402
from pertde.star import gamma_of_mass  # noqa: E402
from pertde.units import CONSTANTS_PERTDE_LEGACY  # noqa: E402

STAR_FILES = os.environ.get(
    "PERTDE_STAR_FILES", os.path.expanduser("~/PerTDE_relatistic/star-files"))
GAMMA_TABLE = os.environ.get(
    "PERTDE_GAMMA_TABLE", os.path.expanduser("~/PerTDE_relatistic/M-gamma.txt"))

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(STAR_FILES, "MAMS1Msun")),
    reason="stellar models not available")


@pytest.fixture(scope="module")
def star() -> Star:
    return Star.load(os.path.join(STAR_FILES, "MAMS1Msun"))


@pytest.fixture(scope="module")
def units(star) -> UnitSystem:
    return UnitSystem(1e6, star.M_star_g, star.R_star_cm,
                      constants=CONSTANTS_PERTDE_LEGACY)


def _stage_one(star, units, backend, **kw):
    orb = backend.orbit(mass_ratio=units.mass_ratio, **kw)
    field = backend.tidal_field(orb)
    Q = quadrupole(star, units, field)
    gamma = gamma_of_mass(star.M_star_msun, GAMMA_TABLE)
    disr = find_disruption(orb, tidal_energy(field, Q),
                           threshold_energy(star, units, gamma))
    q_tde = mode_amplitudes(star, units, field, at_tau=disr.tau)
    return orb, disr, q_tde


# ----------------------------------------------------------------------
# the regression test
# ----------------------------------------------------------------------
def test_mode_amplitudes_at_tau_are_deterministic(star, units):
    """Identical inputs must give bit-identical amplitudes.

    This failed before the ``np.empty`` -> ``np.zeros`` fix, and it failed
    *intermittently*: whether the garbage mattered depended on what had been
    allocated earlier in the process, so running one case before another changed
    the answer.
    """
    orb, disr, q1 = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.0)
    _stage_one(star, units, kerr, Rp=6.2, N=601, spin=0.5)     # perturb the heap
    _, _, q2 = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.0)
    assert np.array_equal(q1, q2)


def test_out_of_plane_amplitudes_vanish(star, units):
    r"""For an equatorial orbit :math:`q_{xz}=q_{yz}=0` exactly.

    These are the components the loop never assigns, which is what made the
    uninitialised-memory bug possible.
    """
    _, _, q = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.3)
    assert np.all(q[:, 0, 2] == 0.0)
    assert np.all(q[:, 2, 0] == 0.0)
    assert np.all(q[:, 1, 2] == 0.0)
    assert np.all(q[:, 2, 1] == 0.0)


def test_amplitudes_are_physically_small(star, units):
    """A linear-response amplitude of order 0.1 is sane; 1e30 is not."""
    _, _, q = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.0)
    assert np.abs(q).max() < 10.0


# ----------------------------------------------------------------------
# sampling and the displacement field
# ----------------------------------------------------------------------
def test_sampling_is_seeded(star, units):
    _, _, q = _stage_one(star, units, newtonian, Rp=14.64, N=601)
    a = sample_star(star, q, 5000, seed=7)
    b = sample_star(star, q, 5000, seed=7)
    c = sample_star(star, q, 5000, seed=8)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2])
    assert not np.array_equal(a[0], c[0])


def test_sampled_radii_follow_the_mass_distribution(star, units):
    """Equal-mass elements: the radial CDF must reproduce m(r)."""
    _, _, q = _stage_one(star, units, newtonian, Rp=14.64, N=601)
    r, _, _ = sample_star(star, q, 200_000, seed=0)
    for frac in (0.25, 0.5, 0.75):
        expected = np.interp(frac, star.m / star.m[-1], star.x)
        assert abs(np.quantile(r, frac) - expected) < 0.01


def test_displacement_is_bounded(star, units):
    """A linear-response displacement must stay of order the stellar radius."""
    _, _, q = _stage_one(star, units, kerr, Rp=6.2, N=601, spin=0.0)
    r, n_hat, xi = sample_star(star, q, 20_000, seed=1)
    assert np.linalg.norm(xi, axis=0).max() < 5.0


def test_displacement_invariant_under_eigenfunction_rescaling(star, units):
    r"""``GYRE``'s normalisation is arbitrary; :math:`\xi` must not depend on it.

    The amplitudes carry :math:`\mathcal D_n/\mathcal N_n` and the eigenfunctions
    carry :math:`\xi^{(n)}`, so the product is degree zero. If this fails, one of
    them has the wrong power.
    """
    orb, disr, q = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.0)
    rng = np.random.default_rng(3)
    scales = rng.uniform(0.4, 2.5, star.n_modes)
    scaled = star.rescaled(scales)

    field = kerr.tidal_field(orb)
    q_scaled = mode_amplitudes(scaled, units, field, at_tau=disr.tau)

    r, n_hat, _ = sample_star(star, q, 3000, seed=2)
    xi_a = displacement_field(star, q, r, n_hat)
    xi_b = displacement_field(scaled, q_scaled, r, n_hat)
    assert np.allclose(xi_a, xi_b, rtol=1e-10, atol=1e-14)


# ----------------------------------------------------------------------
# the perturbed constants
# ----------------------------------------------------------------------
def test_tetrad_is_orthonormal_at_the_disruption_point(star, units):
    """A free, complete check on the tetrad, and one the published code omits.

    It is also what exposed an accuracy problem during development: the
    four-velocity was being interpolated linearly onto the crossing point rather
    than evaluated analytically, which broke orthonormality at 1e-5.
    """
    orb, disr, _ = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=0.5)
    Lz = kerr.angular_momentum(orb.Rp, orb.spin)
    tdot, rdot, phidot = kerr.four_velocity_at(orb, disr.R, disr.tau)
    L = kg.tetrad(disr.R, orb.spin, Lz, tdot, rdot, phidot)
    assert kg.check_tetrad(L, kg.metric(disr.R, orb.spin)) < 1e-12

    # And the reason the helper exists: interpolating the four-velocity instead
    # degrades orthonormality by orders of magnitude at production resolution.
    rdot_interp = float(np.interp(disr.tau, orb.tau, orb.Rdot))
    L_bad = kg.tetrad(disr.R, orb.spin, Lz, tdot, rdot_interp, phidot)
    assert (kg.check_tetrad(L_bad, kg.metric(disr.R, orb.spin))
            > 100 * kg.check_tetrad(L, kg.metric(disr.R, orb.spin)))


@pytest.mark.parametrize("spin", [0.0, 0.6, -0.6])
def test_delta_E_is_linear_in_the_displacement(star, units, spin):
    """The Kesden expressions are linear in X, so doubling X must double dE."""
    orb, disr, _ = _stage_one(star, units, kerr, Rp=8.0, N=601, spin=spin)
    x = np.array([[0.3, -0.2], [0.1, 0.4], [0.0, 0.1]])
    dE1, dLz1, dQ1 = kerr.debris_constants(orb, disr, units, x)
    dE2, dLz2, dQ2 = kerr.debris_constants(orb, disr, units, 2.0 * x)
    assert np.allclose(dE2, 2.0 * dE1, rtol=1e-12)
    assert np.allclose(dLz2, 2.0 * dLz1, rtol=1e-12)


def test_delta_E_has_the_newtonian_magnitude(star, units):
    r"""A unit displacement gives :math:`\delta E \sim GM_{\rm BH}R_\star/R_{\rm TDE}^2`."""
    for Rp, spin in ((6.2, 0.0), (8.0, 0.0), (15.0, 0.0), (6.2, 0.99)):
        orb, disr, _ = _stage_one(star, units, kerr, Rp=Rp, N=601, spin=spin)
        dE, _, _ = kerr.debris_constants(orb, disr, units, np.eye(3))
        expected = units.R_star_bh / disr.R**2
        assert 0.1 < np.max(np.abs(dE)) / expected < 3.0


def test_kerr_delta_E_reduces_to_newtonian(star, units):
    r"""At large :math:`R_{\rm TDE}` the two backends' :math:`\delta E` must agree.

    Compared at a shared point on the orbit rather than at disruption, because a
    wide encounter does not disrupt at all.
    """
    prev = None
    for Rp in (40.0, 200.0, 1000.0):
        ok = kerr.orbit(Rp=Rp, N=401, spin=0.0, mass_ratio=units.mass_ratio)
        on = newtonian.orbit(Rp=Rp, N=401, mass_ratio=units.mass_ratio)
        i = ok.i_pericentre
        dk = Disruption(tau=float(ok.tau[i]), index=i, R=float(ok.R[i]),
                        Phi=float(ok.Phi[i]), Psi=float(ok.Psi[i]), threshold=0.0)
        dn = Disruption(tau=float(on.tau[i]), index=i, R=float(on.R[i]),
                        Phi=float(on.Phi[i]), Psi=float(on.Psi[i]), threshold=0.0)
        # In-plane displacements only, and small, so that the Newtonian
        # backend's exact expression is dominated by its linear term -- the
        # Kesden formula is linear in X by construction, so comparing against a
        # saturating expression would compare two different things. A purely
        # out-of-plane displacement gives dE = 0 exactly in Kerr (z is normal to
        # an equatorial orbit) and a small second-order shift in the Newtonian
        # form, so those directions are excluded deliberately.
        x = 1e-3 * np.array([[1.0, 0.6], [0.0, 0.8], [0.0, 0.0]])
        dEk, _, _ = kerr.debris_constants(ok, dk, units, x)
        dEn, _, _ = newtonian.debris_constants(on, dn, units, x)
        rel = float(np.max(np.abs(dEk / dEn - 1.0)))
        if prev is not None:
            assert rel < prev
        prev = rel
    assert prev < 0.02


# ----------------------------------------------------------------------
# end to end
# ----------------------------------------------------------------------
def test_newtonian_debris_splits_in_half(star, units):
    r""":math:`\varepsilon` is odd in :math:`x_\parallel`, so half the mass returns."""
    orb, disr, q = _stage_one(star, units, newtonian, Rp=14.64, N=1001)
    cloud = compute_debris(star, units, orb, disr, newtonian, q,
                           n_particles=100_000, seed=0)
    assert abs(cloud.bound_fraction - 0.5) < 0.01
    assert cloud.captured_fraction == 0.0


def test_rigid_star_energy_slope(star, units):
    r"""For an undeformed star, :math:`\varepsilon` is linear in :math:`x_\parallel` with slope :math:`(R_p/R_{\rm TDE})^2`.

    Not 1: the disruption happens at :math:`R_{\rm TDE}`, while the
    normalisation uses :math:`R_p`. Getting that factor wrong is a
    tens-of-per-cent error in the fallback curve.
    """
    orb, disr, q = _stage_one(star, units, newtonian, Rp=14.64, N=1001)
    cloud = compute_debris(star, units, orb, disr, newtonian, q,
                           n_particles=100_000, seed=0)
    x_hat = np.array([np.cos(disr.Phi), np.sin(disr.Phi), 0.0])
    x_par = x_hat @ (cloud.r_star_units * cloud.n_hat)
    slope = np.polyfit(x_par, cloud.energy_rigid_over_delta_eps, 1)[0]
    assert np.isclose(slope, (orb.Rp / disr.R) ** 2, rtol=0.02)


def test_deep_retrograde_encounter_captures_debris(star, units):
    r"""Capture is a genuinely relativistic channel, and must be reported as its own fate.

    At :math:`a=-0.99` the retrograde marginally bound orbit sits near
    :math:`5.8M`, so :math:`R_p=6.2M` is an extreme encounter and a large share
    of the debris plunges rather than returning. A Newtonian run can never do
    this, and lumping it in with "unbound" would misattribute the cause.
    """
    orb, disr, q = _stage_one(star, units, kerr, Rp=6.2, N=1001, spin=-0.99)
    cloud = compute_debris(star, units, orb, disr, kerr, q,
                           n_particles=50_000, seed=1)
    assert cloud.captured_fraction > 0.05
    assert cloud.bound_fraction + cloud.unbound_fraction + cloud.captured_fraction == 1.0
    assert cloud.bound_fraction < 0.5


def test_shallow_prograde_encounter_captures_nothing(star, units):
    orb, disr, q = _stage_one(star, units, kerr, Rp=8.0, N=1001, spin=0.0)
    cloud = compute_debris(star, units, orb, disr, kerr, q,
                           n_particles=50_000, seed=1)
    assert cloud.captured_fraction == 0.0
    assert abs(cloud.bound_fraction - 0.5) < 0.01


def test_tidal_deformation_widens_the_energy_distribution(star, units):
    """The whole point of the model: a deformed star spreads debris further in energy."""
    orb, disr, q = _stage_one(star, units, newtonian, Rp=14.64, N=1001)
    cloud = compute_debris(star, units, orb, disr, newtonian, q,
                           n_particles=100_000, seed=0)
    rms_def = np.sqrt(np.mean(cloud.energy_over_delta_eps**2))
    rms_rigid = np.sqrt(np.mean(cloud.energy_rigid_over_delta_eps**2))
    assert rms_def > rms_rigid


def test_fallback_curve_is_normalised_to_total_mass(star, units):
    r""":math:`\int(\dd M/\dd T)\dd T` is the returning fraction, not one."""
    orb, disr, q = _stage_one(star, units, newtonian, Rp=14.64, N=1001)
    cloud = compute_debris(star, units, orb, disr, newtonian, q,
                           n_particles=100_000, seed=0)
    T, rate = cloud.dMdT(bins=200)
    integral = np.sum(rate * np.gradient(T))
    assert 0.3 < integral < cloud.bound_fraction + 0.05


def test_fates_are_exhaustive(star, units):
    orb, disr, q = _stage_one(star, units, kerr, Rp=6.2, N=1001, spin=-0.99)
    cloud = compute_debris(star, units, orb, disr, kerr, q,
                           n_particles=20_000, seed=1)
    assert set(np.unique(cloud.fate)) <= {int(Fate.BOUND), int(Fate.UNBOUND),
                                          int(Fate.CAPTURED)}
    # every bound element has a finite period, and only bound ones do
    assert np.all(np.isfinite(cloud.fallback_time[cloud.fate == Fate.BOUND]))
    assert np.all(np.isnan(cloud.fallback_time[cloud.fate != Fate.BOUND]))

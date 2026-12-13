r"""Tests for the unit system.

These matter more than they look. Every conversion in the package goes through
:meth:`UnitSystem.bh_to_stellar`, so a bug here is a bug everywhere, and it
would be a bug of exactly the kind that produces smooth, plausible, wrong
curves. The tests therefore check the general rule against conversions derived
independently by hand from the published code.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde.units import (  # noqa: E402
    CONSTANTS_PERTDE_LEGACY,
    CONSTANTS_SELF_CONSISTENT,
    DIMENSIONS,
    Dimension,
    UnitSystem,
)

# A solar-mass MESA model around a 10^6 Msun black hole: the reference point
# used throughout the golden masters.
M_STAR_G = 1.9884098706980504e33
R_STAR_CM = 72059797095.86208
MBH = 1e6


@pytest.fixture
def u() -> UnitSystem:
    return UnitSystem(MBH_msun=MBH, M_star_g=M_STAR_G, R_star_cm=R_STAR_CM)


# ----------------------------------------------------------------------
# the general rule against hand-derived special cases
# ----------------------------------------------------------------------
def test_energy_conversion_matches_hand_derivation(u):
    r"""Energy: :math:`X_\star = X_{\rm BH}\,\hat R_\star/q^2`.

    Derived by hand in the notes (§10.2) from the dimensions
    :math:`(a,b,c)=(1,2,-2)`, and it is the conversion ``PerTDE`` performs
    inline as ``calc.Rstar / calc.mass_ratio**2``.
    """
    assert np.isclose(u.bh_to_stellar(1.0, "energy"),
                      u.R_star_bh / u.mass_ratio**2, rtol=1e-14)


def test_time_conversion_matches_hand_derivation(u):
    r"""Time: :math:`X_\star = X_{\rm BH}\sqrt{q/\hat R_\star^3}`.

    ``PerTDE`` performs this inline as ``np.sqrt(mass_ratio / Rstar**3)``.
    """
    assert np.isclose(u.bh_to_stellar(1.0, "time"),
                      np.sqrt(u.mass_ratio / u.R_star_bh**3), rtol=1e-14)


def test_specific_energy_and_length_conversions(u):
    assert np.isclose(u.bh_to_stellar(1.0, "specific_energy"),
                      u.R_star_bh / u.mass_ratio, rtol=1e-14)
    assert np.isclose(u.bh_to_stellar(1.0, "length"), 1.0 / u.R_star_bh, rtol=1e-14)
    assert np.isclose(u.bh_to_stellar(1.0, "mass"), 1.0 / u.mass_ratio, rtol=1e-14)


def test_frequency_is_inverse_of_time(u):
    assert np.isclose(u.bh_to_stellar(1.0, "frequency"),
                      1.0 / u.bh_to_stellar(1.0, "time"), rtol=1e-14)


@pytest.mark.parametrize("kind", sorted(DIMENSIONS))
def test_round_trip(u, kind):
    """bh -> stellar -> bh must be the identity for every known quantity."""
    assert np.isclose(u.stellar_to_bh(u.bh_to_stellar(3.7, kind), kind),
                      3.7, rtol=1e-14)


def test_dimensionless_is_untouched(u):
    assert u.bh_to_stellar(2.5, "dimensionless") == 2.5


def test_conversion_composes(u):
    r"""Consistency: energy = mass x (length/time)^2, so the factors must multiply."""
    f_e = u.bh_to_stellar(1.0, "energy")
    f_m = u.bh_to_stellar(1.0, "mass")
    f_l = u.bh_to_stellar(1.0, "length")
    f_t = u.bh_to_stellar(1.0, "time")
    assert np.isclose(f_e, f_m * (f_l / f_t) ** 2, rtol=1e-12)


def test_unknown_kind_is_refused(u):
    """Silently guessing a dimension is exactly how this goes wrong."""
    with pytest.raises(KeyError, match="unknown quantity"):
        u.bh_to_stellar(1.0, "luminosity")


# ----------------------------------------------------------------------
# CGS
# ----------------------------------------------------------------------
def test_cgs_conversions(u):
    assert np.isclose(u.bh_to_cgs(1.0, "time"), u.t_bh_s, rtol=1e-14)
    assert np.isclose(u.bh_to_cgs(1.0, "length"), u.l_bh_cm, rtol=1e-14)
    assert np.isclose(u.bh_to_cgs(1.0, "mass"),
                      MBH * u.constants.msun_g, rtol=1e-12)


def test_stellar_dynamical_time_is_about_half_an_hour(u):
    """A solar-type star has t_star ~ 1600 s. Order-of-magnitude sanity."""
    assert 1000.0 < u.t_star_s < 3000.0


def test_gyre_omega_conversion(u):
    r"""``GYRE`` frequencies are in stellar units already."""
    omega_gyre = 3.7308927060138912          # the f mode of the 1 Msun model
    assert np.isclose(u.gyre_omega_to_bh(omega_gyre),
                      omega_gyre * np.sqrt(u.mass_ratio / u.R_star_bh**3),
                      rtol=1e-14)


# ----------------------------------------------------------------------
# derived scales
# ----------------------------------------------------------------------
def test_tidal_radius(u):
    r""":math:`r_t = R_\star (M_{\rm BH}/M_\star)^{1/3}`; about 100 stellar radii here."""
    assert np.isclose(u.tidal_radius_bh,
                      u.R_star_bh * u.mass_ratio ** (-1 / 3), rtol=1e-14)
    assert np.isclose(u.length_bh_to_star(u.tidal_radius_bh), 100.0, rtol=1e-3)


def test_length_helpers_are_inverses(u):
    assert np.isclose(u.length_bh_to_star(u.length_star_to_bh(30.0)), 30.0, rtol=1e-14)


def test_days_conversion(u):
    assert np.isclose(u.time_bh_to_days(1.0), u.t_bh_s / 86400.0, rtol=1e-14)


# ----------------------------------------------------------------------
# the constant inconsistency in the published code
# ----------------------------------------------------------------------
def test_legacy_constants_reproduce_pertde_exactly():
    r"""``PerTDE`` computes ``Rstar = (R_star/100) / (MBH * 1476.55)``.

    That 1476.55 m disagrees with the ``MSUN_G = 1.9884e33`` used elsewhere in
    the same file, which implies 1476.62 m. The discrepancy is
    :math:`4.6\times10^{-5}` -- invisible in a figure, fatal to a
    :math:`10^{-13}` comparison. We reproduce it on demand rather than pretend
    it is not there.
    """
    u = UnitSystem(MBH, M_STAR_G, R_STAR_CM, constants=CONSTANTS_PERTDE_LEGACY)
    pertde_value = (R_STAR_CM / 100.0) / (MBH * 1476.55)
    assert np.isclose(u.R_star_bh, pertde_value, rtol=1e-15)
    # the exact number printed by the running published code
    assert np.isclose(u.R_star_bh, 0.4880281541150796, rtol=1e-14)


def test_default_constants_are_self_consistent():
    """The default derives GM_sun/c^2 from G, M_sun and c rather than hard-coding."""
    c = CONSTANTS_SELF_CONSISTENT
    assert np.isclose(c.l_sun_cm, c.G_cgs * c.msun_g / c.c_cgs**2, rtol=1e-15)


def test_the_two_constant_sets_differ_at_the_documented_level():
    rel = abs(CONSTANTS_SELF_CONSISTENT.l_sun_cm / CONSTANTS_PERTDE_LEGACY.l_sun_cm - 1)
    assert 3e-5 < rel < 6e-5, f"expected ~4.6e-5, got {rel:.2e}"


def test_unit_system_is_immutable(u):
    """A unit system that changes mid-calculation is an unfindable bug."""
    with pytest.raises(Exception):
        u.MBH_msun = 2e6


# ----------------------------------------------------------------------
# the dimension bookkeeping itself
# ----------------------------------------------------------------------
def test_geometric_exponent():
    assert Dimension(mass=1, length=2, time=-2).geometric == 1
    assert DIMENSIONS["energy"].geometric == 1
    assert DIMENSIONS["time"].geometric == 1
    assert DIMENSIONS["specific_energy"].geometric == 0


def test_specific_energy_is_dimensionless_in_geometric_units(u):
    r""":math:`\varepsilon/c^2` is dimensionless, so BH-unit values are absolute."""
    assert DIMENSIONS["specific_energy"].geometric == 0
    assert np.isclose(u.bh_to_cgs(1.0, "specific_energy"),
                      u.constants.c_cgs**2, rtol=1e-12)

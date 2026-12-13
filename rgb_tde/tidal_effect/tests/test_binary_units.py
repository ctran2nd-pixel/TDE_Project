r"""Tests for the binary package's code units, :math:`G=M_\odot=R_\odot=1`.

Every conversion in :mod:`bintides` goes through one rule,
:math:`X_{\rm cgs}=X_{\rm code}M_\odot^aR_\odot^bt_0^c`, so a wrong exponent in
the dimension table would be wrong everywhere at once and would produce smooth,
plausible numbers. The tests therefore pin the rule to quantities derived by
hand (the two scales quoted in THEORY.md, the frequency conversion of GYRE
data) and to pertde's independent unit system.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.bodies import available_stars, load_star  # noqa: E402
from bintides.units import (  # noqa: E402
    CONSTANTS_DEFAULT,
    DIMENSIONS,
    CodeUnits,
    Constants,
)
from pertde.units import MSUN_G, UnitSystem  # noqa: E402

G = 6.67430e-8
MSUN = 1.988409870698051e33
RSUN = 6.957e10

#: A 1 Msun-like star (MAMS1Msun's GYRE scale) for the stellar-unit conversions.
FAKE_STAR = SimpleNamespace(M_star_g=1.9884098706980504e33, R_star_cm=72059797095.86208)

HAVE_STARS = bool(available_stars())


@pytest.fixture
def u() -> CodeUnits:
    return CodeUnits()


# ----------------------------------------------------------------------
# the scales quoted in THEORY.md, derived by hand
# ----------------------------------------------------------------------
def test_time_unit_matches_theory(u):
    r""":math:`t_0=\sqrt{R_\odot^3/GM_\odot}=1592.858465636675\,{\rm s}` (THEORY.md, Units)."""
    assert np.isclose(u.time_s, 1592.858465636675, rtol=1e-14, atol=0)
    assert np.isclose(u.time_s, np.sqrt(RSUN**3 / (G * MSUN)), rtol=1e-15, atol=0)


def test_energy_unit_matches_theory(u):
    r""":math:`GM_\odot^2/R_\odot=3.79311090499386\times10^{41}\,{\rm J}` (THEORY.md, Units).

    The rule builds it as :math:`M_\odot R_\odot^2t_0^{-2}`; agreeing with the
    hand formula :math:`GM_\odot^2/R_\odot` is a check that the time exponent is
    applied with the right sign.
    """
    assert np.isclose(u.energy_J, 3.79311090499386e41, rtol=1e-14, atol=0)
    assert np.isclose(u.energy_erg, G * MSUN**2 / RSUN, rtol=1e-14, atol=0)
    assert np.isclose(u.energy_J, u.energy_erg * 1e-7, rtol=1e-15, atol=0)


def test_velocity_and_angular_momentum_units(u):
    r""":math:`R_\odot/t_0\approx437\,{\rm km/s}` and :math:`M_\odot R_\odot^2/t_0`, by hand."""
    t0 = np.sqrt(RSUN**3 / (G * MSUN))
    assert np.isclose(u.velocity_cm_s, RSUN / t0, rtol=1e-14, atol=0)
    assert 436.0 < u.velocity_m_s / 1e3 < 438.0
    assert np.isclose(u.angular_momentum_cgs, MSUN * RSUN**2 / t0, rtol=1e-14, atol=0)
    assert np.isclose(u.angular_momentum_si, u.angular_momentum_cgs * 1e-7, rtol=1e-15)


def test_deformability_unit_is_L5_over_G(u):
    r""":math:`[\lambda]=L^5/G=ML^2T^2`; one code unit must be :math:`R_\odot^5/G`."""
    assert np.isclose(u.factor_cgs("deformability"), RSUN**5 / G, rtol=1e-14, atol=0)


def test_canonical_mode_units(u):
    r""":math:`[u]=[c]=M^{1/2}L` and :math:`[p]=M^{1/2}L/T` (THEORY.md table).

    And the bookkeeping that makes :math:`Q=\sum cu` and the mode energy
    :math:`\tfrac12p:p` dimensionally right: :math:`[c][u]=[Q]` and
    :math:`[p]^2=[E]`.
    """
    t0 = np.sqrt(RSUN**3 / (G * MSUN))
    assert np.isclose(u.factor_cgs("canonical_u"), np.sqrt(MSUN) * RSUN, rtol=1e-14)
    assert np.isclose(u.factor_cgs("canonical_p"), np.sqrt(MSUN) * RSUN / t0, rtol=1e-14)
    assert np.isclose(u.factor_cgs("coupling") * u.factor_cgs("canonical_u"),
                      u.factor_cgs("quadrupole"), rtol=1e-14)
    assert np.isclose(u.factor_cgs("canonical_p") ** 2, u.factor_cgs("energy"), rtol=1e-14)


def test_static_response_is_dimensionally_consistent(u):
    r""":math:`Q=-\lambda\mathcal E`, so :math:`[\lambda][\mathcal E]=[Q]`."""
    assert np.isclose(u.factor_cgs("deformability") * u.factor_cgs("tidal"),
                      u.factor_cgs("quadrupole"), rtol=1e-14)


def test_conversion_composes(u):
    """energy = mass x (length/time)^2: the per-dimension factors must multiply."""
    f = {k: u.factor_cgs(k) for k in ("energy", "mass", "length", "time")}
    assert np.isclose(f["energy"], f["mass"] * (f["length"] / f["time"]) ** 2, rtol=1e-14)


@pytest.mark.parametrize("kind", sorted(DIMENSIONS))
def test_round_trips(u, kind):
    """code -> CGS -> code and code -> SI -> code are the identity for every kind."""
    x = np.array([3.7, -0.25])
    assert np.allclose(u.from_cgs(u.to_cgs(x, kind), kind), x, rtol=1e-14, atol=0)
    assert np.allclose(u.from_si(u.to_si(x, kind), kind), x, rtol=1e-14, atol=0)
    assert np.allclose(u.code_to_stellar(u.stellar_to_code(x, kind, FAKE_STAR), kind, FAKE_STAR),
                       x, rtol=1e-14, atol=0)


def test_unknown_kind_is_refused(u):
    """Silently guessing a dimension is exactly how a wrong power of R gets in."""
    with pytest.raises(KeyError, match="unknown quantity"):
        u.to_cgs(1.0, "luminosity")


def test_convenience_wrappers(u):
    """Hours, days and km/s go through the same rule (no inline factors elsewhere)."""
    assert np.isclose(u.to_hours(1.0), u.time_s / 3600.0, rtol=1e-15)
    assert np.isclose(u.to_days(1.0), u.time_s / 86400.0, rtol=1e-15)
    assert np.isclose(u.from_hours(u.to_hours(2.5)), 2.5, rtol=1e-15)
    assert np.isclose(u.velocity_from_kms(u.velocity_to_kms(0.3)), 0.3, rtol=1e-15)
    assert np.isclose(u.velocity_to_kms(1.0), u.velocity_cm_s / 1e5, rtol=1e-15)


# ----------------------------------------------------------------------
# stellar units -> code units
# ----------------------------------------------------------------------
def test_frequency_conversion_matches_hand_derivation(u):
    r"""GYRE's :math:`\hat\omega` is in :math:`\sqrt{GM_\star/R_\star^3}`.

    Two routes: the code formula :math:`\hat\omega\sqrt{m/r^3}` -- evaluated in
    exactly that form, so it must agree to the last bit -- and the physical one,
    :math:`\omega_{\rm phys}t_0` with :math:`\omega_{\rm phys}=\hat\omega
    \sqrt{GM_\star/R_\star^3}` in rad/s.
    """
    omega_hat = np.array([3.7308927060138912, 0.5, 12.0])
    m, r = FAKE_STAR.M_star_g / MSUN, FAKE_STAR.R_star_cm / RSUN
    code = u.gyre_omega_to_code(FAKE_STAR, omega_hat)
    assert np.array_equal(code, omega_hat * np.sqrt(m / r**3))
    physical = omega_hat * np.sqrt(G * FAKE_STAR.M_star_g / FAKE_STAR.R_star_cm**3)
    assert np.allclose(code, physical * u.time_s, rtol=1e-14, atol=0)


def test_stellar_energy_conversion(u):
    r"""A binding energy :math:`|U|\,GM_\star^2/R_\star` is :math:`|U|m^2/r` in code units."""
    m, r = u.star_mass(FAKE_STAR), u.star_radius(FAKE_STAR)
    assert np.isclose(u.stellar_to_code(0.8, "energy", FAKE_STAR), 0.8 * m**2 / r, rtol=1e-15)


@pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")
def test_frequency_conversion_against_gyre_cycles_per_day(u):
    r"""Independent check from the data: GYRE also stores ``freq`` in cycles/day.

    :math:`\omega_{\rm code}=2\pi\,{\rm freq}\,t_0/86400\,{\rm s}` must equal the
    converted :math:`\hat\omega`. The old converter asserted the same thing at
    :math:`10^{-10}`, the precision GYRE writes ``freq`` to.
    """
    import h5py

    star = load_star("MAMS1Msun")
    with h5py.File(os.path.join(star.source_dir, "summary.h5"), "r") as f:
        units_attr = f.attrs["freq_units"]
        freq = f["freq"][:]
    freq = np.asarray(freq["re"] if freq.dtype.names else freq, dtype=float)
    label = units_attr.decode() if isinstance(units_attr, bytes) else str(units_attr)
    assert label == "CYC_PER_DAY"
    omega_from_freq = u.from_cgs(2 * np.pi * freq / 86400.0, "frequency")
    assert np.allclose(u.gyre_omega_to_code(star, star.omega), omega_from_freq, rtol=1e-10, atol=0)


@pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")
def test_mass_reproduces_old_code_exactly(u):
    """With the binary code's M_sun, MAMS0p15Msun masses 0.14999999999999997 (SPEC)."""
    assert u.star_mass(load_star("MAMS0p15Msun")) == 0.14999999999999997


@pytest.mark.parametrize("kind", ["mass", "length", "time", "frequency", "energy",
                                  "angular_momentum", "tidal_field", "quadrupole"])
def test_bridge_to_pertde_black_hole_units(u, kind):
    r"""code -> stellar (here) -> BH -> CGS (pertde) equals code -> CGS (here).

    This is the route the pertde-limit test takes, and pertde's rule is derived
    independently (geometric units, :math:`G=c=1`), so agreement checks both
    tables and the meaning of "stellar units" in the two packages.
    """
    pu = UnitSystem(MBH_msun=1e6, M_star_g=FAKE_STAR.M_star_g, R_star_cm=FAKE_STAR.R_star_cm)
    x = 0.37
    via_pertde = pu.bh_to_cgs(pu.stellar_to_bh(u.code_to_stellar(x, kind, FAKE_STAR), kind), kind)
    assert np.isclose(via_pertde, u.to_cgs(x, kind), rtol=1e-12, atol=0)


# ----------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------
def test_constants_differ_from_pertde_at_documented_level():
    r"""The binary code's :math:`M_\odot` and pertde's differ by :math:`\sim5\times10^{-6}`.

    That is why bintides carries its own :class:`Constants`; if they ever
    become equal, the module docstring is wrong.
    """
    rel = abs(CONSTANTS_DEFAULT.msun_g / MSUN_G - 1)
    assert 1e-6 < rel < 1e-5


def test_constants_are_injectable_and_validated():
    """Other constants change the scales; nonsense constants are refused."""
    other = CodeUnits(Constants(msun_g=MSUN_G, name="pertde-msun"))
    assert other.mass_g == MSUN_G
    assert not np.isclose(other.time_s, CodeUnits().time_s, rtol=1e-7)
    with pytest.raises(ValueError):
        Constants(G_cgs=-1.0)


def test_units_are_immutable(u):
    """A unit system that changes mid-calculation is an unfindable bug."""
    with pytest.raises(Exception):
        u.constants = Constants()


def test_summary_mentions_t0(u):
    assert "1592.858465636675" in u.summary()

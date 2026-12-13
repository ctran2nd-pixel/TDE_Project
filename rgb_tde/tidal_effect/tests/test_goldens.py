r"""Equivalence against the frozen ``PerTDE`` checkouts.

This is the test that licenses the rewrite. Everything else checks that the new
code is self-consistent; this checks that it computes the *same physics* as the
published implementation, at the parameter points that produced the published
figures.

The fixtures in ``goldens/`` were captured by ``tools/capture_goldens.py`` from
read-only runs of both checkouts and carry the fork commit in their manifest.

Two things to know when reading the tolerances.

**Constants.** The published code mixes two solar-mass conventions, hard-coding
:math:`GM_\odot/c^2=1476.55\,\mathrm{m}` while its own
:math:`M_\odot=1.9884\times10^{33}\,\mathrm{g}` implies :math:`1476.62`. The
:math:`4.6\times10^{-5}` difference rescales every length. We therefore run
these comparisons with :data:`~pertde.units.CONSTANTS_PERTDE_LEGACY`, which
reproduces the published numbers exactly; the package default is the
self-consistent set.

**Gauge.** The zero of the Marck angle is a frame-orientation choice. The two
codes make different ones, which rotates individual components of
:math:`\mathcal E_{ij}` by a constant. Every *observable* -- :math:`E_Q`,
:math:`R_{\rm TDE}`, the debris distribution -- is invariant, so those are what
is compared for Kerr orbits.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde.backends import kerr, newtonian  # noqa: E402
from pertde.disruption import NoDisruption, find_disruption, threshold_energy  # noqa: E402
from pertde.response import love_number, quadrupole, tidal_energy  # noqa: E402
from pertde.star import Star, gamma_of_mass  # noqa: E402
from pertde.units import CONSTANTS_PERTDE_LEGACY, UnitSystem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDENS = os.path.join(HERE, "..", "goldens")
FORK = "relatistic"          # the checkout carrying the relativistic branch

STAR_FILES = os.environ.get(
    "PERTDE_STAR_FILES", os.path.expanduser("~/PerTDE_relatistic/star-files"))
GAMMA_TABLE = os.environ.get(
    "PERTDE_GAMMA_TABLE", os.path.expanduser("~/PerTDE_relatistic/M-gamma.txt"))

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(GOLDENS, FORK, "manifest.json")),
    reason="golden fixtures absent; run tools/run_capture.sh")


def _manifest(fork: str = FORK) -> dict:
    with open(os.path.join(GOLDENS, fork, "manifest.json")) as fh:
        return json.load(fh)


def _load(case_id: str, fork: str = FORK) -> dict:
    return dict(np.load(os.path.join(GOLDENS, fork, f"{case_id}.npz")))


def _ok_cases(fork: str = FORK, orbit: str | None = None) -> list[dict]:
    cases = [c for c in _manifest(fork)["cases"] if c["status"] == "ok"]
    if orbit:
        cases = [c for c in cases if c["orbit"] == orbit]
    return cases


def _recompute(case: dict):
    """Rerun a golden case through the new package. Returns (star, units, field, Q, E_Q)."""
    star = Star.load(os.path.join(STAR_FILES, case["star"]))
    units = UnitSystem(MBH_msun=1e6, M_star_g=star.M_star_g,
                       R_star_cm=star.R_star_cm,
                       constants=CONSTANTS_PERTDE_LEGACY)
    backend = newtonian if case["orbit"] == "nwtn" else kerr
    orb = backend.orbit(Rp=case["Rp"], N=case["N"], spin=case["a"],
                        mass_ratio=units.mass_ratio)
    field = backend.tidal_field(orb)
    Q = quadrupole(star, units, field)
    return star, units, field, Q, tidal_energy(field, Q)


# ----------------------------------------------------------------------
# stellar input: must be exact
# ----------------------------------------------------------------------
@pytest.mark.parametrize("star_name", ["MAMS1Msun", "MAMS2Msun", "MAMS8Msun"])
def test_stellar_scalars_match(star_name):
    case = next(c for c in _ok_cases() if c["star"] == star_name)
    star = Star.load(os.path.join(STAR_FILES, star_name))
    assert np.isclose(star.U_bind, case["result__U"], rtol=1e-13)
    assert np.isclose(gamma_of_mass(star.M_star_msun, GAMMA_TABLE),
                      case["result__gamma"], rtol=1e-13)


def test_overlap_integrals_match():
    """``D^2/N`` is dimensionless, so it must agree without any conversion."""
    case = _ok_cases()[0]
    g = _load(case["id"])
    star = Star.load(os.path.join(STAR_FILES, case["star"]))
    assert np.allclose(star.overlap_ratio(), g["overlap_Q"], rtol=1e-12)


def test_mode_frequencies_match():
    case = _ok_cases()[0]
    g = _load(case["id"])
    star = Star.load(os.path.join(STAR_FILES, case["star"]))
    units = UnitSystem(1e6, star.M_star_g, star.R_star_cm,
                       constants=CONSTANTS_PERTDE_LEGACY)
    assert np.allclose(units.gyre_omega_to_bh(star.omega), g["omega"], rtol=1e-12)


# ----------------------------------------------------------------------
# Newtonian: everything should match, including the tidal tensor
# ----------------------------------------------------------------------
@pytest.mark.parametrize("case", _ok_cases(orbit="nwtn"),
                         ids=lambda c: c["id"] if isinstance(c, dict) else "")
def test_newtonian_matches_golden(case):
    """The Newtonian branch shares a gauge with the published code, so compare everything."""
    g = _load(case["id"])
    star, units, field, Q, E_Q = _recompute(case)

    assert np.allclose(field.orbit.tau, g["t"], rtol=1e-12)
    assert np.allclose(field.orbit.R, g["R"], rtol=1e-11)
    assert np.allclose(field.orbit.Phi, g["Phi"], rtol=1e-11, atol=1e-13)

    for a, b in ((0, 0), (1, 1), (2, 2), (0, 1)):
        ref = g[f"E_{a}{b}"]
        # E_xx and E_yy cross zero (at cos^2 Phi = 1/3), so a pure relative
        # tolerance is meaningless there. Scale the absolute tolerance to the
        # magnitude of the field instead.
        atol = 1e-12 * np.max(np.abs(ref))
        assert np.allclose(field.E[a, b], ref, rtol=1e-11, atol=atol), f"E_{a}{b}"

    peak = np.max(np.abs(g["TidalEnergy"]))
    assert np.max(np.abs(E_Q - g["TidalEnergy"])) / peak < 1e-10


# ----------------------------------------------------------------------
# Kerr: compare gauge-invariant quantities
# ----------------------------------------------------------------------
@pytest.mark.parametrize("case", _ok_cases(orbit="rel"),
                         ids=lambda c: c["id"] if isinstance(c, dict) else "")
def test_kerr_matches_golden(case):
    r"""Radius, angular momentum and :math:`E_Q` are gauge independent.

    Individual :math:`\mathcal E_{ij}` components are not, because the two codes
    orient the parallel-transported frame differently; see the module docstring.
    """
    g = _load(case["id"])
    star, units, field, Q, E_Q = _recompute(case)

    assert np.isclose(kerr.angular_momentum(case["Rp"], case["a"]),
                      float(g["scalar__Lz"]), rtol=1e-12)

    # The orbit agrees to a few times 1e-4, and the residual is the published
    # code's, not ours. It integrates the geodesic with scipy's *defaults*
    # (RK45, rtol=1e-3), starts from Rp(1+1e-6) rather than the turning point,
    # and resamples a mirrored grid through a cubic spline. Our integration is
    # self-converged: changing rtol from 1e-11 to 1e-13 moves R by 7e-14
    # (tests/test_orbits.py::test_kerr_orbit_is_converged), and the orbit passes
    # four independent analytic checks that the published one cannot -- exact
    # pericentre, exact eigenvalue structure, the 1+6/(Rp-2) ratio, and the
    # Newtonian limit. So this tolerance brackets *their* discretisation error.
    assert np.allclose(field.orbit.R, g["R"], rtol=1e-3)

    peak = np.max(np.abs(g["TidalEnergy"]))
    rel = np.max(np.abs(E_Q - g["TidalEnergy"])) / peak
    assert rel < 3e-3, f"E_Q differs by {rel:.2e}"


@pytest.mark.parametrize("case", _ok_cases(), ids=lambda c: c["id"] if isinstance(c, dict) else "")
def test_disruption_point_matches_golden(case):
    """The headline number of stage one: where along the orbit the star dies."""
    g = _load(case["id"])
    star, units, field, Q, E_Q = _recompute(case)
    gamma = gamma_of_mass(star.M_star_msun, GAMMA_TABLE)
    thr = threshold_energy(star, units, gamma)

    assert np.isclose(thr, float(g["scalar__threshold"]), rtol=1e-12)

    d = find_disruption(field.orbit, E_Q, thr)
    tol = 1e-8 if case["orbit"] == "nwtn" else 3e-4
    assert np.isclose(d.R / case["Rp"], float(g["scalar__R_TDE"]) / case["Rp"], rtol=tol)


# ----------------------------------------------------------------------
# survival must still be survival
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "case", [c for c in _manifest()["cases"] if c["status"] == "no_disruption"],
    ids=lambda c: c["id"] if isinstance(c, dict) else "")
def test_non_disrupting_cases_still_survive(case):
    """Where the published code raised, we must raise ``NoDisruption`` -- catchably."""
    star, units, field, Q, E_Q = _recompute(case)
    gamma = gamma_of_mass(star.M_star_msun, GAMMA_TABLE)
    thr = threshold_energy(star, units, gamma)
    with pytest.raises(NoDisruption) as exc:
        find_disruption(field.orbit, E_Q, thr)
    assert 0.0 < exc.value.ratio < 1.0


# ----------------------------------------------------------------------
# the Love number, against the literature rather than against PerTDE
# ----------------------------------------------------------------------
def test_love_number_against_polytrope():
    r""":math:`k_2=\tfrac32\lambda` should be near the :math:`n=3` polytrope value 0.0144."""
    star = Star.load(os.path.join(STAR_FILES, "MAMS1Msun"))
    k2 = 1.5 * love_number(star)
    assert 0.011 < k2 < 0.018, f"k2 = {k2:.5f}"

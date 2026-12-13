r"""The bridge to pertde: on a prescribed orbit, bintides' mode energy is pertde's :math:`E_Q`.

One deformable star (``MAMS1Msun``, all 33 modes) passes a :math:`10^6M_\odot`
point mass on a parabola with pericentre :math:`2r_t` (:math:`\beta=1/2`; the
mode energy stays below :math:`10^{-3}` of the binding energy, so nothing
disrupts). With ``Binary(backreaction=False)`` the orbit is the point-mass
Kepler orbit pertde prescribes, and oscillators started from rest at
:math:`\tau_0` integrate exactly the retarded convolution that pertde
discretises. Since :math:`\dot E_{\rm modes}=-\tfrac12\dot Q:\mathcal E`,
integrating by parts gives pertde's ``tidal_energy``: :math:`E_{\rm modes}=E_Q`.

Units go code :math:`\to` star (:meth:`CodeUnits.code_to_stellar`) :math:`\to`
black hole (:meth:`pertde.units.UnitSystem.stellar_to_bh`) and back. The two
packages' solar masses differ at :math:`5\times10^{-6}`, so pertde's
``UnitSystem`` gets bintides' :math:`M_\odot`; otherwise the mass ratio would.

Tolerance. pertde integrates with the trapezoid rule on a uniform grid, an
:math:`O(\Delta\tau^2)` error; bintides integrates the ODE to
:math:`10^{-10}`. The comparison therefore uses two nested grids (:math:`N`
and :math:`2N-1` points on :math:`|\Omega_p\tau|\le8`, so :math:`\Delta\tau`
halves) and asserts second-order convergence (the difference falls by
:math:`4\pm0.2`), a fine-grid difference within 1.2 times the Richardson
estimate :math:`|E_N-E_{2N}|/3`, and agreement of the Richardson-extrapolated
:math:`E_Q` to :math:`2\times10^{-5}` of the peak (measured
:math:`3.7\times10^{-6}`, the fourth-order remainder). The quadrupole is held
to the same, component by component, which also fixes the sign convention
that an energy cannot see (:math:`Q\to-Q`).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pertde.backends import newtonian  # noqa: E402
from pertde.response import love_number, quadrupole, tidal_energy  # noqa: E402
from pertde.units import Constants as PertdeConstants  # noqa: E402
from pertde.units import UnitSystem  # noqa: E402

from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.diagnostics import binding_fraction, energies, quadrupoles  # noqa: E402
from bintides.evolve import evolve  # noqa: E402
from bintides.initial import from_position_velocity  # noqa: E402
from bintides.units import CodeUnits  # noqa: E402

pytestmark = pytest.mark.skipif(not available_stars(), reason="GYRE star files absent")

M_BH = 1e6          #: point-mass companion, M_sun
BETA = 0.5          #: r_t / R_p
SPAN = 8.0          #: |Omega_p tau| <= SPAN
N = 400             #: coarse pertde grid; the fine one has 2N - 1 points


@pytest.fixture(scope="module")
def bridge():
    star = load_star("MAMS1Msun")
    code = CodeUnits()
    bh = UnitSystem(MBH_msun=M_BH, M_star_g=star.M_star_g, R_star_cm=star.R_star_cm,
                    constants=PertdeConstants(msun_g=code.constants.msun_g))

    def to_code(x, kind):
        return code.stellar_to_code(bh.bh_to_stellar(x, kind), kind, star)

    def to_bh(x, kind):
        return bh.stellar_to_bh(code.code_to_stellar(x, kind, star), kind)

    Rp = bh.tidal_radius_bh / BETA
    t_max = SPAN / newtonian.pericentre_frequency(Rp, bh.mass_ratio)
    runs = {}
    for n in (N, 2 * N - 1):
        orbit = newtonian.orbit(Rp, tau=np.linspace(-t_max, t_max, n), mass_ratio=bh.mass_ratio)
        field = newtonian.tidal_field(orbit)
        Q = quadrupole(star, bh, field)
        runs[n] = (orbit, Q, tidal_energy(field, Q))

    orbit = runs[2 * N - 1][0]
    binary = Binary(TidalBody.from_star(star, code), TidalBody.point_mass("BH", M_BH, 1.0),
                    backreaction=False)
    r0, phi0 = to_code(orbit.R[0], "length"), orbit.Phi[0]
    radial = np.array([np.cos(phi0), np.sin(phi0), 0.0])
    angular = np.array([-np.sin(phi0), np.cos(phi0), 0.0])
    V0 = (to_code(orbit.Rdot[0], "velocity") * radial
          + r0 * to_code(orbit.phidot[0], "frequency") * angular)
    y0 = from_position_velocity(binary, r0 * radial, V0, "zero")
    traj = evolve(binary, y0, to_code(2 * t_max, "time"), samples=2 * N - 1, rtol=1e-10,
                  atol=1e-30)
    return {"star": star, "binary": binary, "traj": traj, "runs": runs,
            "E_modes": to_bh(energies(binary, traj).E_modes[0], "energy"),
            "Q": to_bh(quadrupoles(binary, traj)[0], "quadrupole"),
            "R": to_bh(traj.separation, "length")}


@pytest.mark.parametrize("kind", ["all", "g", "f", "p"])
def test_love_number_is_pertde_love_number(kind):
    """``k2 = 1.5 lambda``: the same mode sum, once in code units and once in stellar units."""
    star = load_star("MAMS1Msun")
    assert TidalBody.from_star(star, kind=kind).k2 == pytest.approx(
        1.5 * love_number(star, kind=kind), rel=1e-14)


def test_orbit_is_pertde_parabola(bridge):
    orbit = bridge["runs"][2 * N - 1][0]
    assert np.max(np.abs(bridge["R"] / orbit.R - 1.0)) < 1e-12


def test_encounter_does_not_disrupt(bridge):
    assert np.max(binding_fraction(bridge["binary"], bridge["traj"])[0]) < 1e-3


def _check_second_order(new, coarse, fine, scale):
    """The three assertions of the module docstring, for one quantity."""
    err_fine = np.max(np.abs(new - fine)) / scale
    err_coarse = np.max(np.abs(new[..., ::2] - coarse)) / scale
    estimate = np.max(np.abs(coarse - fine[..., ::2])) / 3 / scale
    richardson = (4 * fine[..., ::2] - coarse) / 3
    assert 3.8 < err_coarse / err_fine < 4.2
    assert err_fine < 1.2 * estimate
    assert np.max(np.abs(new[..., ::2] - richardson)) / scale < 2e-5


def test_mode_energy_is_pertde_tidal_energy(bridge):
    E = bridge["E_modes"]
    (_, _, E_coarse), (_, _, E_fine) = bridge["runs"][N], bridge["runs"][2 * N - 1]
    _check_second_order(E, E_coarse, E_fine, np.max(E))
    assert E[-1] == pytest.approx(E_fine[-1], rel=1e-5)      # energy left in the modes


def test_quadrupole_is_pertde_quadrupole(bridge):
    Q = bridge["Q"]
    (_, Q_coarse, _), (_, Q_fine, _) = bridge["runs"][N], bridge["runs"][2 * N - 1]
    _check_second_order(Q, Q_coarse, Q_fine, np.max(np.abs(Q)))

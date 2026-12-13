"""Checks of the three pieces giant_pertde.py adds to perTDE, and of its input reading.

Run from the repository root:  python -m pytest scripts/giant_pertde/tests -q
"""
import importlib.util
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "pipeline" / "giant_pertde.py"
SPEC = importlib.util.spec_from_file_location("giant_pertde_tested", MODULE)
gp = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gp
SPEC.loader.exec_module(gp)


@pytest.fixture
def pertde_modules():
    return gp.import_pertde()          # tidal_effect/pertde inside this repository


def test_fft_quadrupole_equals_pertde_quadrupole(pertde_modules):
    """The FFT shortcut gives the same Q(tau) and E_Q(tau) as perTDE's matrix product."""
    pertde, newtonian, _ = pertde_modules
    star = gp.SpectralStar("fixture", 1.9884e33, 6.957e10, 0.8, np.array([0.8, 1.7, 3.0]), np.array([0.03, 0.01, 0.002]))
    units = pertde.UnitSystem(1e6, star.M_star_g, star.R_star_cm)
    tau = np.linspace(-500.0, 500.0, 101)
    orbit = newtonian.orbit(100.0, mass_ratio=units.mass_ratio, tau=tau)
    field = newtonian.tidal_field(orbit)

    fft = gp.stellar_quadrupole(star, units, field, pertde, mode_chunk=2)
    dense = pertde.quadrupole(star, units, field)
    np.testing.assert_allclose(fft, dense, rtol=2e-11, atol=np.max(abs(dense)) * 1e-12)
    assert np.all(fft[:, :, 0] == 0)
    energy_dense = pertde.tidal_energy(field, dense)
    np.testing.assert_allclose(pertde.tidal_energy(field, fft), energy_dense,
                               rtol=2e-10, atol=np.max(abs(energy_dense)) * 1e-11)


def test_fft_quadrupole_constant_drive_matches_driven_oscillator(pertde_modules):
    """One mode, constant tide switched on at tau = 0: Q = -A E (1 - cos(omega tau)) / omega^2."""
    pertde, _, _ = pertde_modules
    star = gp.SpectralStar("fixture", 1.0, 1.0, 0.8, np.array([1.7]), np.array([0.2]))
    units = SimpleNamespace(mass_ratio=1.0, R_star_bh=1.0, gyre_omega_to_bh=lambda x: x)
    tau = np.linspace(0, 1, 2001)
    tide = np.zeros((3, 3, len(tau)))
    tide[0, 0] = -2
    tide[1, 1] = 1
    tide[2, 2] = 1
    field = SimpleNamespace(orbit=SimpleNamespace(tau=tau), E=tide)

    q = gp.stellar_quadrupole(star, units, field, pertde)
    amplitude = (16 * math.pi / 15) * 0.2
    omega = 1.7
    expected = -amplitude * tide[0, 0] * (1 - np.cos(omega * tau)) / omega**2
    np.testing.assert_allclose(q[0, 0], expected, rtol=2e-6, atol=2e-8)


def test_uniform_sphere_binding_energy_and_no_silent_grid_coarsening(tmp_path, pertde_modules):
    """|U| = 3/5 G M^2 / R for a uniform sphere; a grid above max_samples is refused."""
    pertde, newtonian, _ = pertde_modules
    x = np.linspace(0, 1, 1001)
    model = tmp_path / "model.mesa"
    with model.open("w") as stream:
        stream.write(f"{len(x)} {4 * math.pi / 3} 1 1 101\n")
        for i, r in enumerate(x, 1):
            stream.write(f"{i} {r:.17g} {4 * math.pi * r**3 / 3:.17g} 0 0 0 1 0 0 1\n")
    assert gp.mesa_structure(model)["U_bind"] == pytest.approx(0.6, rel=2e-6)

    star = gp.SpectralStar("fixture", 1.0, 1.0, 0.6, np.array([100.0]), np.array([0.1]))
    units = pertde.UnitSystem(1e6, star.M_star_g, star.R_star_cm)
    with pytest.raises(ValueError, match="no coarsening"):
        gp.time_grid(star, units, 100.0, newtonian, 96, 0.01, 0.1, 11)


def test_time_grid_meets_both_resolution_limits(pertde_modules):
    pertde, newtonian, _ = pertde_modules
    star = gp.SpectralStar("fixture", 1.9884e33, 6.957e10, 0.8, np.array([2.0, 20.0]), np.array([0.01, 0.001]))
    units = pertde.UnitSystem(1e6, star.M_star_g, star.R_star_cm)
    tau, info = gp.time_grid(star, units, 100.0, newtonian, span=12, max_dkappa=0.02,
                             max_omega_dt=0.1, max_samples=200001)
    assert len(tau) % 2 == 1 and tau[len(tau) // 2] == pytest.approx(0, abs=1e-10)
    assert info["dkappa"] <= 0.02 and info["omega_max_dt"] <= 0.1 * (1 + 1e-12)
    assert tau[0] * info["omega_p"] == pytest.approx(-12)
    assert tau[-1] * info["omega_p"] == pytest.approx(12)


def test_largest_crossing_picks_the_outermost_and_needs_a_surviving_edge():
    ratio = lambda x: 1 - (x - 0.2) * (x - 0.4)          # crosses 1 at x = 0.2 and x = 0.4
    x = np.array([0.1, 0.25, 0.35, 0.5])
    crossing = gp.largest_crossing(x, [ratio(v) for v in x], 1.0, ratio, xtol=1e-7)
    assert crossing["root"] == pytest.approx(0.4, abs=1e-6)
    assert crossing["bracket"] == [0.35, 0.5]
    # outermost point still disrupts -> the critical pericentre lies beyond the scan
    assert gp.largest_crossing([0.1, 0.2], [2.0, 1.5], 1.0, lambda v: 3 - 5 * v, xtol=1e-7) is None


def test_load_star_reads_the_table_and_rejects_a_changed_one(tmp_path):
    star, record = gp.load_star("1M_10R")
    assert star.n_modes == record["count"] == 99
    assert np.all(np.diff(star.omega) > 0) and np.all(star.D2_over_N >= 0)

    copy = tmp_path / "1M_10R"
    shutil.copytree(gp.MODE_ROOT / "1M_10R", copy)
    with (copy / "modes.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed since it was exported"):
        gp.load_star("1M_10R", mode_root=tmp_path)

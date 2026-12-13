"""Background and canonical mode functions for matching (bintides.matching.profiles)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from bintides import TidalBody, load_star
from bintides.matching.profiles import mode_derivatives, mode_functions, reconstruct_mode_derivatives


@pytest.fixture(scope="module", params=["MAMS0p15Msun", "MAMS1Msun", "MAMS2Msun"])
def modes(request):
    body = TidalBody.from_star(load_star(request.param), kind="all")
    return body, mode_functions(body)


def trapz(y, x):
    return np.trapz(y, x)


def test_canonical_functions_have_unit_inertia(modes):
    """int rho r^2 (f^2 + 6 h^2) dr = 1, the canonical normalisation of Part I."""
    body, m = modes
    b = m.background
    inertia = trapz(b.rho * b.r**2 * (m.f**2 + 6 * m.h**2), b.r)
    assert np.allclose(inertia, 1.0, rtol=1e-12)


def test_linear_coupling_from_functions(modes):
    r"""c_n = sqrt(32 pi/15) * int rho r^3 (f + 3h) dr reproduces the body's coupling.

    With f = s xi_r / sqrt(M N) in code units the integral is s R sqrt(M) D / sqrt(N),
    and Part I's c = sqrt(32 pi/15 M R^2 D^2/N); the sign convention makes s D >= 0.
    """
    body, m = modes
    b = m.background
    overlap = trapz(b.rho * b.r**3 * (m.f + 3 * m.h), b.r)
    c = np.sqrt(32 * np.pi / 15) * overlap
    assert np.allclose(c, body.coupling, rtol=1e-11, atol=1e-14 * np.max(body.coupling))


def test_pressure_equals_mesa_pressure(modes):
    """p0 = G M rho/(R c1 V2) equals MESA's own pressure column at every shared radius."""
    body, m = modes
    b = m.background
    path = Path(body.star.source_dir) / f"{body.name}.mesa"
    if not path.exists():
        pytest.skip(f"{path} not available")
    lines = path.read_text().splitlines()
    R_cm = float(lines[0].split()[2].replace("D", "E"))
    rows = np.array([[float(v.replace("D", "E")) for v in line.split()] for line in lines[1:]])
    _, ia, ib = np.intersect1d(np.round(b.x, 14), np.round(rows[:, 1] / R_cm, 14), return_indices=True)
    assert ia.size >= 0.9 * rows.shape[0]
    c = body.units.constants
    p_mesa = rows[ib, 4] / (c.G_cgs * c.msun_g**2 / c.rsun_cm**4)
    assert np.max(np.abs(b.pressure[ia] - p_mesa) / p_mesa) < 1e-14


def test_background_positive_and_consistent(modes):
    body, m = modes
    b = m.background
    assert b.r[0] == 0.0 and np.all(np.diff(b.r) >= 0)
    assert np.all(b.rho > 0) and np.all(b.pressure > 0) and np.all(b.gamma1 > 1)
    assert b.M_r[-1] == pytest.approx(body.mass, rel=1e-5)
    assert len(b.sources) == body.n_modes + 1
    assert all(len(v) == 64 for v in b.sources.values())


def test_native_gyre_perturbations_are_canonical_and_supply_the_slopes(modes):
    """The current rich detail fields, not a re-integrated potential, define f' and h'."""
    body, m = modes
    d = mode_derivatives(m)
    b = m.background
    assert m.native is not None
    scale = body.sign / np.sqrt(b.mass * body.norm)
    for k, order in enumerate(body.n_pg):
        with h5py.File(Path(body.star.source_dir) / f"detail.l2.n{int(order):+d}.h5") as source:
            def real(name):
                values = source[name][:]
                return values["re"] if values.dtype.names else values
            assert np.allclose(d.phi[k], real("eul_Phi") * b.mass / b.radius**2 * scale[k])
            assert np.allclose(d.dphi[k], real("deul_Phi") * b.mass / b.radius**3 * scale[k])
            assert np.allclose(d.p_euler[k], real("eul_P") * b.pressure * scale[k] / b.radius)
            assert np.allclose(d.p_lagrange[k], real("lag_P") * b.pressure * scale[k] / b.radius)
    np.testing.assert_allclose(d.p_euler, b.rho * ((m.omega**2)[:, None] * b.r * m.h - d.phi), rtol=1e-7,
                               atol=1e-13 * np.abs(d.p_euler).max())
    np.testing.assert_allclose(d.p_lagrange, d.p_euler - b.rho * b.gravity * m.f, rtol=1e-7,
                               atol=1e-13 * np.abs(d.p_lagrange).max())


def test_potential_reconstruction_is_explicit_for_synthetic_functions(modes):
    _, m = modes
    synthetic = replace(m, native=None)
    with pytest.raises(ValueError, match="native GYRE perturbations"):
        mode_derivatives(synthetic)
    rebuilt = reconstruct_mode_derivatives(synthetic)
    assert rebuilt.df.shape == m.f.shape
    assert np.all(np.isfinite(rebuilt.dh))

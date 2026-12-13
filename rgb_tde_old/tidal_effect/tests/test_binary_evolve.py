r"""Tests for the integrator wrapper: termination, events, the record, and trajectory symmetries.

Point-mass runs have closed forms -- a Kepler ellipse returns to its start, a
radial fall reaches contact at a known time, a hyperbola reaches its start
radius again after a known flight time -- so the three terminations and the
pericentre event are checked against numbers computed here. Runs with modes
check what the equations promise along a whole trajectory: an exactly
periodic circular orbit, time reversal, invariance under eigenfunction
normalisation, the Newtonian homology, rotation covariance, and the
prescribed-orbit limit conserving the orbital energy. One short run is
compared with the old code's golden trajectory.

Energies are computed inline here, so these tests do not depend on
:mod:`bintides.diagnostics`.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import bintides.evolve as evolve_module  # noqa: E402
from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.evolve import evolve  # noqa: E402
from bintides.initial import (  # noqa: E402
    circular,
    eccentric,
    encounter,
    from_position_velocity,
    kepler_period,
)
from bintides.stf import to_components, to_tensor  # noqa: E402
from bintides.types import IntegrationError, Trajectory  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS, needs_legacy_stars  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")
HAVE_STARS = bool(available_stars())
needs_stars = pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")

#: Two point masses with the old test's masses; radii set the contact distance.
KEPLER = Binary(TidalBody.point_mass("p1", 0.3, 0.3), TidalBody.point_mass("p2", 0.5, 0.45))


@pytest.fixture(scope="module")
def stars():
    if not HAVE_STARS:
        pytest.skip("GYRE star files absent")
    return {name: load_star(name) for name in ("MAMS0p15Msun", "MAMS0p3Msun")}


@pytest.fixture(scope="module")
def legacy_stars():
    if not HAVE_LEGACY_STARS:
        pytest.skip("legacy PerTDE GYRE star files absent")
    return {name: load_star(name, star_dir=LEGACY_STAR_DIR)
            for name in ("MAMS0p15Msun", "MAMS0p3Msun")}


@pytest.fixture(scope="module")
def unequal(stars):
    """Current 0.15 + 0.3 Msun pair with all 21 + 41 l=2 modes."""
    return Binary(TidalBody.from_star(stars["MAMS0p15Msun"]),
                  TidalBody.from_star(stars["MAMS0p3Msun"]))


@pytest.fixture(scope="module")
def f_only(stars):
    """0.15 + 0.3 Msun, f mode only: cheap, still unequal and fully 3-D."""
    return Binary(TidalBody.from_star(stars["MAMS0p15Msun"], kind="f"),
                  TidalBody.from_star(stars["MAMS0p3Msun"], kind="f"))


def orbital_energy(binary: Binary, y: np.ndarray) -> np.ndarray:
    R, V, _, _ = binary.layout.unpack(y)
    return 0.5 * binary.mu * np.sum(V * V, axis=0) - np.prod(binary.masses) / np.sqrt(
        np.sum(R * R, axis=0))


def mode_energy(binary: Binary, y: np.ndarray) -> np.ndarray:
    _, _, u, p = binary.layout.unpack(y)
    omega2 = (binary.omega**2).reshape((-1,) + (1,) * (u.ndim - 1))
    return 0.5 * np.sum(p * p + omega2 * u * u, axis=(0, 1))


def blockwise_error(binary: Binary, a: np.ndarray, b: np.ndarray) -> float:
    """Largest R, V, u, p block error, each relative to that block's size in ``b``."""
    worst = 0.0
    for sl in (binary.layout.R_slice, binary.layout.V_slice,
               binary.layout.u_slice, binary.layout.p_slice):
        scale = np.max(np.abs(b[sl])) if b[sl].size else 0.0
        if scale > 0:
            worst = max(worst, float(np.max(np.abs(a[sl] - b[sl])) / scale))
    return worst


def excited(binary: Binary, y: np.ndarray, seed: int, level: float = 1.0) -> np.ndarray:
    """``y`` plus free oscillations in every STF component, of the size of the static tide."""
    rng = np.random.default_rng(seed)
    R, V, u, p = (a.copy() for a in binary.layout.unpack(y))
    scale = level * np.max(np.abs(u), axis=1, keepdims=True)
    u += scale * rng.normal(size=u.shape)
    p += binary.omega[:, None] * scale * rng.normal(size=p.shape)
    return binary.layout.pack(R, V, u, p)


# ----------------------------------------------------------------------
# input validation and the record
# ----------------------------------------------------------------------
def test_evolve_validates_its_inputs():
    y0 = eccentric(KEPLER, 3.0, 0.2)
    good = dict(t_end=1.0)
    cases = [
        (dict(t_end=0.0), "t_end must be finite and positive"),
        (dict(t_end=-1.0), "t_end must be finite and positive"),
        (dict(t_end=np.nan), "t_end must be finite and positive"),
        (dict(t_end=np.inf), "t_end must be finite and positive"),
        (dict(t_end="1"), "t_end must be a real number"),
        (dict(good, samples=1), "samples must be at least 2"),
        (dict(good, samples=2.5), "samples must be an integer"),
        (dict(good, samples=10.0), "samples must be an integer"),
        (dict(good, samples=True), "samples must be an integer"),
        (dict(good, rtol=0.0), r"rtol must lie in \(0, 1\)"),
        (dict(good, rtol=1.0), r"rtol must lie in \(0, 1\)"),
        (dict(good, atol=-1e-3), r"atol must lie in \(0, 1\)"),
        (dict(good, max_step=0.0), "max_step must be positive"),
        (dict(good, max_step=np.nan), "max_step must be positive"),
        (dict(good, outbound_radius=KEPLER.contact_radius), "outbound_radius must be finite"),
        (dict(good, outbound_radius=np.inf), "outbound_radius must be finite"),
        (dict(good, label=3), "label must be a string"),
        (dict(good, meta=[1]), "meta must be a dict"),
        (dict(good, meta={"binary": 1}), r"meta may not set \['binary'\]"),
        (dict(good, meta={"x": np.nan}), "meta must be strict JSON"),
        (dict(good, meta={"x": np.zeros(2)}), "meta must be strict JSON"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            evolve(KEPLER, y0, **kwargs)
    with pytest.raises(ValueError, match=r"y0 must have shape \(6,\)"):
        evolve(KEPLER, np.zeros(7), 1.0)
    with pytest.raises(ValueError, match="y0 must be finite"):
        evolve(KEPLER, np.r_[y0[:5], np.nan], 1.0)
    with pytest.raises(ValueError, match="not outside contact"):
        evolve(KEPLER, np.r_[KEPLER.contact_radius, 0, 0, 0, 1, 0], 1.0)
    with pytest.raises(TypeError):
        evolve("binary", y0, 1.0)
    assert evolve(KEPLER, y0, 0.1, samples=np.int64(5)).N == 5


def test_trajectory_records_its_inputs():
    y0 = eccentric(KEPLER, 3.0, 0.2)
    traj = evolve(KEPLER, y0, 2.5, samples=11, rtol=1e-11, atol=1e-13, max_step=0.5,
                  label="kepler", meta={"initial": {"kind": "eccentric", "a": 3.0, "e": 0.2}})
    assert isinstance(traj, Trajectory)
    assert traj.termination == "time_limit"
    assert traj.t.shape == (11,) and traj.y.shape == (6, 11)
    assert traj.t[0] == 0.0 and traj.t[-1] == 2.5
    assert np.allclose(np.diff(traj.t), 0.25, rtol=1e-14, atol=0)
    assert np.array_equal(traj.y[:, 0], y0)
    solver = traj.solver
    assert solver["method"] == "DOP853"
    assert (solver["rtol"], solver["atol"], solver["max_step"]) == (1e-11, 1e-13, 0.5)
    assert solver["t_end"] == 2.5 and solver["samples"] == 11
    assert solver["outbound_radius"] is None
    assert solver["nfev"] > 0 and solver["accepted_steps"] > 0 and solver["seconds"] > 0
    meta = traj.meta
    assert meta["label"] == "kepler" and meta["initial"]["kind"] == "eccentric"
    assert meta["version"]
    rebuilt = Binary.from_spec(meta["binary"], from_files=False)
    assert np.array_equal(rebuilt.masses, KEPLER.masses)
    json.dumps({"solver": solver, "meta": meta}, allow_nan=False)
    assert evolve(KEPLER, y0, 1.0, max_step=np.inf).solver["max_step"] is None


def test_integration_failure_raises(monkeypatch):
    """A failed solve is an internal error with its own type, never a silent result."""
    def failing(*args, **kwargs):
        return SimpleNamespace(success=False, message="Required step size is less than spacing",
                               t=np.array([0.0, 0.7]))

    monkeypatch.setattr(evolve_module, "solve_ivp", failing)
    with pytest.raises(IntegrationError, match="Required step size") as info:
        evolve(KEPLER, eccentric(KEPLER, 3.0, 0.2), 1.0)
    assert info.value.t == 0.7


# ----------------------------------------------------------------------
# terminations and events against closed forms (point masses)
# ----------------------------------------------------------------------
def test_kepler_ellipse_returns_and_finds_its_pericentre():
    r"""One period returns the start; the one pericentre is at :math:`P/2`, :math:`a(1-e)`, :math:`\pi`.

    The apocentre start has :math:`\dot r=0` going negative, which the
    direction filter must not count.
    """
    a, e = 3 * KEPLER.contact_radius, 0.35
    y0 = eccentric(KEPLER, a, e)
    P = kepler_period(KEPLER, a)
    traj = evolve(KEPLER, y0, P, samples=65, rtol=2e-12, atol=2e-14)
    assert traj.termination == "time_limit"
    assert np.max(np.abs(traj.y[:, -1] - y0)) < 2e-9
    peri = traj.pericentres
    assert len(peri) == 1 and peri.states.shape == (6, 1)
    assert peri.times[0] == pytest.approx(P / 2, rel=1e-10)
    R = peri.states[:3, 0]
    assert np.linalg.norm(R) == pytest.approx(a * (1 - e), rel=1e-10)
    assert abs(np.arctan2(R[1], R[0])) == pytest.approx(np.pi, rel=1e-10)
    # DOP853 is not symplectic: the energy drifts at the tolerance (2e-11 here).
    assert np.max(np.abs(orbital_energy(KEPLER, traj.y) / orbital_energy(KEPLER, y0) - 1)) < 5e-11


def test_samples_do_not_change_the_integration():
    """The output grid is read off the dense output; steps and events are untouched (audit 51)."""
    y0 = eccentric(KEPLER, 3.0, 0.5)
    coarse = evolve(KEPLER, y0, 30.0, samples=11)
    fine = evolve(KEPLER, y0, 30.0, samples=3001)
    assert coarse.solver["nfev"] == fine.solver["nfev"]
    assert np.array_equal(coarse.pericentres.times, fine.pericentres.times)
    assert np.array_equal(coarse.y[:, -1], fine.y[:, -1])
    assert np.array_equal(coarse.y, fine.y[:, ::300])


def test_radial_fall_terminates_at_contact():
    r"""From :math:`r_0` at escape speed, contact at
    :math:`t=\tfrac23(r_0^{3/2}-r_c^{3/2})/\sqrt{2M}`.
    """
    r0, rc, M = 3 * KEPLER.contact_radius, KEPLER.contact_radius, KEPLER.total_mass
    y0 = from_position_velocity(KEPLER, [r0, 0, 0], [-np.sqrt(2 * M / r0), 0, 0])
    t_contact = (2 / 3) * (r0**1.5 - rc**1.5) / np.sqrt(2 * M)
    traj = evolve(KEPLER, y0, 1.2 * t_contact, samples=29, rtol=2e-12, atol=2e-14,
                  outbound_radius=2 * r0)
    assert traj.termination == "contact"
    assert traj.t[-1] == pytest.approx(t_contact, rel=1e-10)
    assert traj.separation[-1] == pytest.approx(rc, abs=1e-12)
    assert np.all(traj.separation >= rc - 1e-12)
    assert len(traj.pericentres) == 0


def test_hyperbola_terminates_at_the_outbound_radius():
    r"""The flight time from :math:`R_0` back to :math:`R_0`, from the hyperbolic anomaly.

    The outgoing radius equals the start radius: the start lies on it, moving
    inward, and must not trigger the (upward) event.
    """
    rp, R0 = 2 * KEPLER.contact_radius, 8 * KEPLER.contact_radius
    M = KEPLER.total_mass
    v_inf = 0.25 * np.sqrt(M / KEPLER.contact_radius)
    y0 = encounter(KEPLER, rp, v_inf, R0)
    a_abs = M / v_inf**2
    ecc = 1 + rp / a_abs
    anomaly = np.arccosh((R0 / a_abs + 1) / ecc)
    flight = 2 * np.sqrt(a_abs**3 / M) * (ecc * np.sinh(anomaly) - anomaly)
    traj = evolve(KEPLER, y0, 1.2 * flight, samples=51, rtol=2e-12, atol=2e-14,
                  outbound_radius=R0)
    assert traj.termination == "outbound_radius"
    assert traj.t[-1] == pytest.approx(flight, rel=2e-10)
    assert traj.separation[-1] == pytest.approx(R0, abs=2e-11)
    assert len(traj.pericentres) == 1
    assert traj.pericentres.times[0] == pytest.approx(flight / 2, rel=1e-9)
    assert np.linalg.norm(traj.pericentres.states[:3, 0]) == pytest.approx(rp, rel=1e-10)


def test_time_limit_without_events():
    y0 = encounter(KEPLER, 2 * KEPLER.contact_radius, 0.1, 20 * KEPLER.contact_radius)
    traj = evolve(KEPLER, y0, 1.0, samples=5, outbound_radius=30 * KEPLER.contact_radius)
    assert traj.termination == "time_limit" and traj.t[-1] == 1.0
    assert len(traj.pericentres) == 0 and traj.pericentres.states.shape == (6, 0)


# ----------------------------------------------------------------------
# trajectories with modes
# ----------------------------------------------------------------------
@needs_stars
def test_circular_orbit_is_periodic(f_only):
    r"""The circular state returns after :math:`2\pi/\Omega`; the radius never moves; the
    :math:`m=\pm2` pair rotates at :math:`2\Omega`. Its pericentre events are roundoff
    and are deliberately not counted.
    """
    r = 2.5 * f_only.contact_radius
    y0, Omega = circular(f_only, r)
    period = 2 * np.pi / Omega
    traj = evolve(f_only, y0, period, samples=49, rtol=2e-11, atol=2e-13)
    assert traj.termination == "time_limit"
    assert np.max(np.abs(traj.separation - r)) < 2e-9 * r
    assert blockwise_error(f_only, traj.y[:, -1], y0) < 3e-9
    _, _, u0, _ = f_only.layout.unpack(y0)
    phase = 2 * Omega * traj.t
    u = traj.u
    scale = np.max(np.abs(u0[:, 1]))
    assert np.max(np.abs(u[:, 1] - np.cos(phase) * u0[:, 1, None])) < 1e-8 * scale
    assert np.max(np.abs(u[:, 2] - np.sin(phase) * u0[:, 1, None])) < 1e-8 * scale
    assert np.max(np.abs(u[:, 0] - u0[:, 0, None])) < 1e-8 * scale


@needs_stars
def test_prescribed_orbit_conserves_orbital_energy(unequal):
    r"""``backreaction=False``: :math:`E_{\rm orb}` constant, Kepler orbit, modes still pumped.

    With backreaction on, the same start exchanges orbital energy with the
    modes at a level far above the integration error.
    """
    a = 3 * unequal.contact_radius
    P = kepler_period(unequal, a)
    off = Binary(unequal.body1, unequal.body2, backreaction=False)
    y0 = excited(off, eccentric(off, a, 0.5), seed=31)
    traj = evolve(off, y0, 0.6 * P, samples=201, rtol=1e-11, atol=1e-15)
    E_orb = orbital_energy(off, traj.y)
    assert np.max(np.abs(E_orb / E_orb[0] - 1)) < 1e-11
    E_modes = mode_energy(off, traj.y)
    assert np.ptp(E_modes) > 1e-2 * E_modes[0]

    control = Binary(TidalBody.point_mass("c1", unequal.masses[0], unequal.radii[0]),
                     TidalBody.point_mass("c2", unequal.masses[1], unequal.radii[1]))
    kepler = evolve(control, y0[:6], 0.6 * P, samples=201, rtol=1e-11, atol=1e-15)
    assert np.max(np.abs(traj.y[:6] - kepler.y[:6])) < 1e-9 * a

    coupled = evolve(unequal, y0, 0.6 * P, samples=201, rtol=1e-11, atol=1e-15)
    drift = np.max(np.abs(orbital_energy(unequal, coupled.y) / E_orb[0] - 1))
    assert drift > 1e3 * np.max(np.abs(E_orb / E_orb[0] - 1))


@needs_stars
def test_time_reversal_retraces_the_trajectory(unequal):
    r"""Integrate, flip :math:`(V,p)\to(-V,-p)`, integrate again: back to :math:`\mathcal Ty_0`.

    All 42 modes, all five components excited (audit 31). DOP853 is not
    time-symmetric, so the residual is set by the tolerance (3e-11 measured).
    """
    a = 5 * unequal.contact_radius
    y0 = excited(unequal, eccentric(unequal, a, 0.3), seed=313131, level=0.5)
    flip = np.ones(unequal.layout.size)
    flip[unequal.layout.V_slice] = flip[unequal.layout.p_slice] = -1.0
    leg = 0.1 * kepler_period(unequal, a)
    forward = evolve(unequal, y0, leg, samples=101, rtol=1e-12, atol=1e-17)
    back = evolve(unequal, flip * forward.y[:, -1], leg, samples=101, rtol=1e-12, atol=1e-17)
    assert blockwise_error(unequal, back.y[:, -1], flip * y0) < 2e-10
    assert blockwise_error(unequal, back.y[:, ::-1], flip[:, None] * forward.y) < 2e-10


@needs_stars
def test_trajectory_is_invariant_under_eigenfunction_normalisation(unequal):
    """Rescaled eigenfunctions (signed, 1e-3..1e3) give the same canonical trajectory.

    With the examples' step cap (0.12 stellar dynamical times) the fastest p
    modes are resolved, both runs take the same steps, and the agreement is at
    rounding. Without it those modes are under-resolved, a one-ulp change in
    ``c`` can flip one step acceptance, and the runs then differ at the
    tolerance level instead (~1e-5 of the p block here) -- a statement about
    resolution, not about invariance.
    """
    rng = np.random.default_rng(32)

    def factors(body):
        return rng.choice([-1, 1], body.n_modes) * 10 ** rng.uniform(-3, 3, body.n_modes)

    rescaled = Binary(unequal.body1.rescaled(factors(unequal.body1)),
                      unequal.body2.rescaled(factors(unequal.body2)))
    a = 4 * unequal.contact_radius
    y0 = eccentric(unequal, a, 0.4)
    assert blockwise_error(unequal, eccentric(rescaled, a, 0.4), y0) < 1e-14
    t_end = 0.3 * kepler_period(unequal, a)
    settings = dict(samples=51, rtol=1e-10, atol=2e-13,
                    max_step=0.12 * unequal.body1.dynamical_time)
    one = evolve(unequal, y0, t_end, **settings)
    two = evolve(rescaled, y0, t_end, **settings)
    assert one.solver["nfev"] == two.solver["nfev"]
    assert blockwise_error(unequal, two.y, one.y) < 1e-12


@needs_stars
def test_trajectory_obeys_newtonian_homology(f_only):
    r"""Masses :math:`\times a`, lengths :math:`\times b`: the same trajectory at :math:`\tau t`.

    Pure relative error control (tiny ``atol``) makes DOP853's step choice
    invariant under the componentwise rescaling, so the agreement is at
    rounding level (audit 44: :math:`a=3.7`, :math:`b=1.6`).
    """
    a, b = 3.7, 1.6
    tau = np.sqrt(b**3 / a)

    def homologous(body):
        return TidalBody(name=body.name, mass=a * body.mass, radius=b * body.radius,
                         n_pg=body.n_pg, omega=body.omega / tau, norm=body.norm,
                         overlap=body.overlap, xi_r_surface=body.xi_r_surface,
                         xi_h_surface=body.xi_h_surface, U_bind=body.U_bind, kind=body.kind)

    scaled = Binary(homologous(f_only.body1), homologous(f_only.body2))
    S = np.empty(f_only.layout.size)
    S[f_only.layout.R_slice] = b
    S[f_only.layout.V_slice] = np.sqrt(a / b)
    S[f_only.layout.u_slice] = np.sqrt(a) * b
    S[f_only.layout.p_slice] = a / np.sqrt(b)
    sep = 4 * f_only.contact_radius
    y0 = excited(f_only, from_position_velocity(
        f_only, [sep, 0.2 * sep, -0.3 * sep], [0.1, 0.5, 0.2], "adiabatic"), seed=44)
    t_end = 0.3 * kepler_period(f_only, sep)
    one = evolve(f_only, y0, t_end, samples=41, rtol=1e-12, atol=1e-300, max_step=0.05)
    two = evolve(scaled, S * y0, tau * t_end, samples=41, rtol=1e-12, atol=1e-300,
                 max_step=0.05 * tau)
    assert np.allclose(two.t, tau * one.t, rtol=1e-14, atol=0)
    assert blockwise_error(f_only, two.y, S[:, None] * one.y) < 1e-12


def rotate(binary: Binary, y: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Vectors to ``O x``, STF amplitudes to ``O u O^T``; ``y`` is ``(size,)`` or ``(size, N)``."""
    R, V, u, p = binary.layout.unpack(y)

    def stf(c):
        T = to_tensor(c, axis=1)
        return to_components(np.einsum("ia,naj...,jb->nib...", rot, T, rot.T), axis=1)

    return binary.layout.pack(np.einsum("ij,j...->i...", rot, R),
                              np.einsum("ij,j...->i...", rot, V), stf(u), stf(p))


@needs_stars
def test_trajectory_is_rotation_covariant(f_only):
    """A rotated start gives the rotated trajectory (audit 30's generic 3-D rotation)."""
    k = np.array([0.39, -0.72, 0.57])
    k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rot = np.eye(3) + np.sin(0.731) * K + (1 - np.cos(0.731)) * K @ K
    a = 4.5 * f_only.contact_radius
    y0 = excited(f_only, eccentric(f_only, a, 0.35), seed=30)
    t_end = 1.1 * kepler_period(f_only, a)
    one = evolve(f_only, y0, t_end, samples=201, rtol=2e-12, atol=2e-15)
    two = evolve(f_only, rotate(f_only, y0, rot), t_end, samples=201, rtol=2e-12, atol=2e-15)
    assert blockwise_error(f_only, two.y, rotate(f_only, one.y, rot)) < 1e-9


@needs_stars
def test_zero_overlap_mode_oscillates_freely(stars):
    r"""A mode with :math:`D=0` has :math:`c=0`: it rings at :math:`\omega`, ignoring the orbit."""
    f = TidalBody.from_star(stars["MAMS0p3Msun"], kind="f")
    free = TidalBody(name="free", mass=f.mass, radius=f.radius, n_pg=f.n_pg, omega=f.omega,
                     norm=f.norm, overlap=np.zeros(1), xi_r_surface=f.xi_r_surface,
                     xi_h_surface=f.xi_h_surface, U_bind=f.U_bind, kind="f")
    binary = Binary(free, TidalBody.point_mass("companion", 0.5, 0.45))
    r = 3 * binary.contact_radius
    y0 = from_position_velocity(binary, [r, 0, 0], [0, np.sqrt(binary.total_mass / r), 0])
    rng = np.random.default_rng(318)
    y0[6:] = rng.normal(scale=1e-5, size=10)
    _, _, u0, p0 = binary.layout.unpack(y0)
    duration = 1.23 * 2 * np.pi / free.omega[0]
    traj = evolve(binary, y0, duration, samples=31, rtol=2e-12, atol=2e-14)
    wt = free.omega[0] * duration
    _, _, u1, p1 = binary.layout.unpack(traj.y[:, -1])
    assert np.allclose(u1, u0 * np.cos(wt) + p0 * np.sin(wt) / free.omega[0], rtol=0, atol=1e-12)
    assert np.allclose(p1, p0 * np.cos(wt) - free.omega[0] * u0 * np.sin(wt), rtol=0, atol=1e-12)


@needs_legacy_stars
def test_matches_old_code_contact_infall(legacy_stars):
    """Smoke comparison with a golden trajectory: radial fall of the 0.15 Msun pair onto contact.

    Same solver settings, so the same steps: nfev, termination and the end
    time agree, and states agree far inside the tolerance E's full regression
    uses (rtol 1e-8): the old run's own rerun scatter is ~1e-13.
    """
    binary = Binary(TidalBody.from_star(legacy_stars["MAMS0p15Msun"]),
                    TidalBody.from_star(legacy_stars["MAMS0p15Msun"]))
    with np.load(os.path.join(GOLDEN, "traj__contact_infall.npz")) as g:
        y0, t_full, idx, y_old = g["y0"], g["t_full"], g["sample_indices"], g["y"]
        meta = json.loads(str(g["meta_json"]))
    manifest = json.load(open(os.path.join(GOLDEN, "manifest.json")))
    case = next(c for c in manifest["trajectories"] if c["id"] == "contact_infall")
    built = case["construction"]
    assert np.array_equal(from_position_velocity(binary, [built["R0"], 0, 0],
                                                 [built["V0"], 0, 0]), y0)
    traj = evolve(binary, y0, built["t_end"], samples=built["samples"], rtol=built["rtol"],
                  atol=built["atol"])
    assert traj.termination == meta["termination"] == "contact"
    assert traj.solver["nfev"] == meta["nfev"]
    assert traj.solver["accepted_steps"] == meta["accepted_steps"]
    assert traj.t[-1] == pytest.approx(t_full[-1], rel=1e-13)
    assert blockwise_error(binary, traj.y[:, idx], y_old) < 1e-11

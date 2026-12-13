r"""Tests for the observables: energies, angular momenta, shapes, conservation.

Three layers.

1. **Goldens.** All 16 diagnostics of the old code, at its 20 seeded random
   states for each of the four star pairs (``goldens/binary/unit__*.npz``,
   sample index first there, time last here), agree to 1e-14 relative: the
   star data are the old data to rounding, so any larger difference is a
   formula difference.
2. **Identities.** The exchange laws and the torque balance against the chain
   rule of the *old* equations of motion (the golden ``rhs``), so they test the
   energy and angular-momentum definitions without depending on
   :mod:`bintides.system`; the circular-polarisation ratio
   :math:`J_z/E=2/\omega`; the Noether generator written with an explicit
   Levi-Civita tensor; the surface bound (never below the sampled maximum,
   sharp at :math:`\sqrt{17}`, rotation invariant); and the rms identity against
   the mass-weighted integral of the reconstructed displacement field.
3. **Bookkeeping.** One state against a stack, arrays against a Trajectory,
   conservation and the run summary against the old run metadata.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides import diagnostics as dg  # noqa: E402
from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.density import (  # noqa: E402
    displacement_field,
    l2_displacement,
    radial_profiles,
    surface_bound,
)
from bintides.stf import BASIS, to_components, to_tensor  # noqa: E402
from bintides.types import Events, Trajectory  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")

pytestmark = pytest.mark.skipif(
    not (HAVE_LEGACY_STARS and os.path.isdir(GOLDEN)),
    reason="legacy PerTDE GYRE star files or binary goldens absent")

#: The golden star pairs: id -> ((model, kind), (model, kind)).
PAIRS = {
    "equal_0p15": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "all")),
    "unequal_0p15_0p3": (("MAMS0p15Msun", "all"), ("MAMS0p3Msun", "all")),
    "f1Msun_g0p5": (("MAMS1Msun", "f"), ("MAMS0p5Msun", "g")),
    "0p15_pointmass": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "none")),
}

#: The old ``integrate._metadata`` keys (INVENTORY D4).
OLD_RUN_KEYS = {
    "label", "model", "star_names", "masses_msun", "radii_rsun", "mode_orders", "rtol",
    "atol", "max_step", "nfev", "accepted_steps", "integration_seconds", "termination",
    "time_unit_seconds", "energy_unit_joule", "angular_momentum_unit_si",
    "duration_seconds", "minimum_sampled_separation_rsun", "max_abs_energy_error",
    "energy_reference_scale", "energy_exchange_scale",
    "energy_error_over_reference_scale", "energy_error_over_exchange_scale",
    "relative_angular_momentum_error", "E_orb_initial", "E_orb_final", "E_modes_final",
    "E_interaction_final", "max_mode_binding_fraction", "max_rms_displacement_fraction",
    "max_sampled_surface_displacement", "max_surface_displacement_bound",
    "minimum_surface_enclosure_gap_rsun", "pericenter_times", "pericenter_radii_rsun",
    "pericenter_angles",
}


def _binary(spec) -> Binary:
    return Binary(*(TidalBody.from_star(load_star(name, star_dir=LEGACY_STAR_DIR), kind=kind)
                    for name, kind in spec))


@pytest.fixture(scope="module")
def binaries() -> dict:
    return {pid: _binary(spec) for pid, spec in PAIRS.items()}


@pytest.fixture(scope="module")
def unit() -> dict:
    return {pid: dict(np.load(os.path.join(GOLDEN, f"unit__{pid}.npz"))) for pid in PAIRS}


def _kind(name: str, orders: list) -> str:
    if not orders:
        return "none"
    body = TidalBody.from_star(load_star(name, star_dir=LEGACY_STAR_DIR))
    for kind in ("all", "g", "f", "p"):
        if body.n_pg[body.mode_indices(kind)].tolist() == list(orders):
            return kind
    raise ValueError(f"no mode family of {name} has orders {orders}")


def golden_trajectory(case: str, backreaction: bool = True):
    """``(binary, trajectory, old metadata)`` for ``traj__<case>.npz``.

    The goldens record pericentre times, radii and angles but not states, so
    each event state is rebuilt with :math:`\\boldsymbol R=r(\\cos\\phi,\\sin\\phi,0)`
    and everything else zero -- enough for the radius and angle bookkeeping.
    """
    z = np.load(os.path.join(GOLDEN, f"traj__{case}.npz"))
    meta = json.loads(str(z["meta_json"]))
    binary = Binary(*(TidalBody.from_star(load_star(n, star_dir=LEGACY_STAR_DIR), kind=_kind(n, o))
                      for n, o in zip(meta["star_names"], meta["mode_orders"])),
                    backreaction=backreaction)
    angle = np.array(meta["pericenter_angles"])
    radius = np.array(meta["pericenter_radii_rsun"])
    states = np.zeros((binary.layout.size, angle.size))
    states[0], states[1] = radius * np.cos(angle), radius * np.sin(angle)
    solver = {k: meta[k] for k in ("rtol", "atol", "max_step", "nfev", "accepted_steps")}
    solver["seconds"] = meta["integration_seconds"]
    traj = Trajectory(z["t"], z["y"], binary.layout, meta["termination"],
                      Events(np.array(meta["pericenter_times"]), states),
                      solver=solver, meta={"label": meta["label"]})
    return binary, traj, meta


def _rotation(angle=0.731, axis=(0.39, -0.72, 0.57)) -> np.ndarray:
    """A generic 3-D rotation (audit 30)."""
    k = np.asarray(axis) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _rotate_state(binary: Binary, y: np.ndarray, rot: np.ndarray) -> np.ndarray:
    R, V, u, p = binary.layout.unpack(y)

    def turn(c):
        T = to_tensor(c, axis=1)
        return to_components(np.einsum("ia,nab...,jb->nij...", rot, T, rot), axis=1)

    return binary.layout.pack(rot @ R, rot @ V, turn(u), turn(p))


# ----------------------------------------------------------------------
# 1. goldens
# ----------------------------------------------------------------------
@pytest.mark.parametrize("pid", PAIRS)
def test_all_sixteen_old_diagnostics_at_the_golden_states(pid, binaries, unit):
    """Every old diagnostic, transposed to time-last, to 1e-14 relative (measured 5.4e-16)."""
    z = unit[pid]
    obs = dg.observables(binaries[pid], z["y"].T)
    assert len(obs) == 16
    for key, value in obs.items():
        old = np.moveaxis(z[f"diag_{key}"], 0, -1)
        assert value.shape == old.shape, key
        scale = max(float(np.max(np.abs(old))), 1e-300)
        np.testing.assert_allclose(value, old, rtol=1e-14, atol=1e-14 * scale, err_msg=key)


@pytest.mark.parametrize("pid", PAIRS)
def test_surface_displacement_matches_the_old_surface_goldens(pid, binaries, unit):
    sampled, bound = dg.surface_displacement(binaries[pid], unit[pid]["y"].T)
    np.testing.assert_allclose(sampled, unit[pid]["surface_sampled"].T, rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(bound, unit[pid]["surface_bound"].T, rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize("pid", PAIRS)
def test_one_state_equals_a_column_of_the_stack(pid, binaries, unit):
    binary, y = binaries[pid], unit[pid]["y"].T
    stack = dg.observables(binary, y)
    for i in (0, 7):
        one = dg.observables(binary, y[:, i])
        for key in stack:
            np.testing.assert_allclose(np.asarray(one[key]), np.asarray(stack[key])[..., i],
                                       rtol=1e-15, atol=0, err_msg=key)
    assert np.ndim(dg.energies(binary, y[:, 0]).E_orb) == 0
    assert isinstance(dg.energies(binary, y[:, 0]).E_orb, float)


def test_trajectory_and_array_inputs_agree():
    binary, traj, _ = golden_trajectory("capture_fonly")
    a, b = dg.energies(binary, traj), dg.energies(binary, traj.y)
    assert np.array_equal(a.E_total, b.E_total) and np.array_equal(a.E_modes, b.E_modes)
    assert np.array_equal(dg.angular_momenta(binary, traj).J_total,
                          dg.angular_momenta(binary, traj.y).J_total)
    other = _binary(PAIRS["equal_0p15"])
    with pytest.raises(ValueError, match="modes"):
        dg.energies(other, traj)
    with pytest.raises(ValueError, match="shape"):
        dg.energies(binary, traj.y[:-1])


# ----------------------------------------------------------------------
# 2. energy and angular momentum identities
# ----------------------------------------------------------------------
@pytest.mark.parametrize("pid", PAIRS)
def test_exchange_laws_against_the_old_equations_of_motion(pid, binaries, unit):
    r"""Chain rule of :math:`E_{\rm orb}, E_{\rm modes}, E_{\rm int}` along the old rhs.

    The laws use only :math:`Q`, :math:`\dot Q=\sum cp` and the analytic
    :math:`\mathcal E`, :math:`\dot{\mathcal E}` (A's ``tidal_rate``); the chain
    rule uses the golden :math:`\dot V,\dot u,\dot p` of the old code. They
    agree to 2e-12 of the tidal power (cancellation of :math:`\dot V` against
    the point-mass acceleration in the stored rhs), and
    :math:`\dot H=0` along the old rhs to the same level: a factor error in any
    energy definition would show at order one.
    """
    binary, z = binaries[pid], unit[pid]
    y, ydot = z["y"].T, z["rhs"].T
    R, V, u, p = binary.layout.unpack(y)
    _, Vdot, udot, pdot = binary.layout.unpack(ydot)
    r = np.linalg.norm(R, axis=0)
    point_mass = -binary.total_mass * R / r**3
    dE_orb = binary.mu * np.sum(V * (Vdot - point_mass), axis=0)
    per_mode = np.sum(p * pdot + binary.omega[:, None, None] ** 2 * u * udot, axis=1)
    dE_modes = np.stack([per_mode[s].sum(axis=0) for s in binary.mode_slices])
    Q, Qdot = binary.quadrupole_components(u), binary.quadrupole_components(udot)
    dE_int = 0.5 * np.sum(Qdot * binary.tidal_components(R) + Q * binary.tidal_rate(R, V),
                          axis=(0, 1))

    laws = dg.energy_rates(binary, y)
    assert laws.rate
    scale = np.maximum(np.abs(dE_orb), np.abs(dE_modes).max(axis=0))
    assert np.all(scale > 0)
    for law, chain in ((laws.E_orb, dE_orb), (laws.E_int, dE_int),
                       (laws.E_modes[0], dE_modes[0]), (laws.E_modes[1], dE_modes[1])):
        assert np.max(np.abs(law - chain) / scale) < 1e-11
    assert np.max(np.abs(laws.per_mode - per_mode).max(axis=0) / scale) < 1e-11
    assert np.max(np.abs(laws.E_total) / scale) < 1e-14
    assert np.max(np.abs(dE_orb + dE_modes.sum(axis=0) + dE_int) / scale) < 1e-11


def test_exchange_laws_with_the_backreaction_off(binaries, unit):
    """A prescribed orbit: no orbital power, and H changes by the tidal work."""
    on = binaries["unequal_0p15_0p3"]
    off = Binary(on.body1, on.body2, backreaction=False)
    y = unit["unequal_0p15_0p3"]["y"].T
    a, b = dg.energy_rates(on, y), dg.energy_rates(off, y)
    assert np.all(b.E_orb == 0)
    np.testing.assert_allclose(b.E_total, -a.E_orb, rtol=1e-12)
    assert np.array_equal(a.E_modes, b.E_modes) and np.array_equal(a.E_int, b.E_int)


@pytest.mark.parametrize("pid", PAIRS)
def test_torque_balance_against_the_old_equations_of_motion(pid, binaries, unit):
    r"""Torque balance, :math:`\dot{\boldsymbol J}_{\rm orb}=-\dot{\boldsymbol J}_{\rm modes}`.

    Both equal :math:`(3/R^3)\sum_AM_B\boldsymbol n\times(Q_A\boldsymbol n)`.

    :math:`\dot{\boldsymbol J}_{\rm modes}=\boldsymbol J(u,\dot p)` by bilinearity
    (:math:`\boldsymbol J(p,p)=0`). Measured 4e-11 of the torque, set by the
    cancellation in :math:`\boldsymbol R\times\dot{\boldsymbol V}`.
    """
    binary, z = binaries[pid], unit[pid]
    y, ydot = z["y"].T, z["rhs"].T
    R, V, u, p = binary.layout.unpack(y)
    _, Vdot, _, pdot = binary.layout.unpack(ydot)
    dJ_orb = binary.mu * np.cross(R, Vdot, axis=0)
    dJ_modes = dg.angular_momenta(binary, binary.layout.pack(R, V, u, pdot)).J_modes
    r = np.linalg.norm(R, axis=0)
    n = R / r
    Q = dg.quadrupoles(binary, y)
    closed = sum(3.0 / r**3 * binary.masses[1 - A]
                 * np.cross(n, np.einsum("ij...,j...->i...", Q[A], n), axis=0)
                 for A in (0, 1))
    torque = np.linalg.norm(closed, axis=0)
    assert np.all(torque > 0)
    assert np.max(np.linalg.norm(dJ_orb + dJ_modes, axis=0) / torque) < 1e-9
    assert np.max(np.linalg.norm(dJ_orb - closed, axis=0) / torque) < 1e-9


def test_circular_polarisation_carries_two_over_omega(binaries):
    r"""A free prograde mode has :math:`E=A^2\omega^2` and :math:`J_z=2A^2\omega`.

    The mode is :math:`u=A(\cos\phi B_1+\sin\phi B_2)`, :math:`p=\dot u`.

    Audit 29: :math:`J_z/E=2/\omega`; reversing the polarisation flips
    :math:`J_z`; an axisymmetric (:math:`B_0`) mode carries none.
    """
    binary = binaries["equal_0p15"]
    j, amplitude, phase = 3, 2.5e-4, 0.9
    omega = binary.omega[j]
    u = np.zeros((binary.n_modes, 5))
    p = np.zeros_like(u)
    u[j, 1], u[j, 2] = amplitude * np.cos(phase), amplitude * np.sin(phase)
    p[j, 1], p[j, 2] = -amplitude * omega * np.sin(phase), amplitude * omega * np.cos(phase)
    R, V = np.array([3.0, 0.0, 0.0]), np.zeros(3)
    pro = binary.layout.pack(R, V, u, p)
    E = dg.energies(binary, pro).per_mode[j]
    J = dg.angular_momenta(binary, pro)
    assert E == pytest.approx(amplitude**2 * omega**2, rel=1e-14)
    np.testing.assert_allclose(J.J_modes, [0, 0, 2 * amplitude**2 * omega], rtol=1e-14,
                               atol=1e-30)
    assert J.J_modes[2] / E == pytest.approx(2 / omega, rel=1e-14)
    np.testing.assert_allclose(J.per_body[1], 0.0)
    retro = dg.angular_momenta(binary, binary.layout.pack(R, V, u, -p)).J_modes
    np.testing.assert_allclose(retro, -J.J_modes, rtol=1e-15)
    u0, p0 = np.zeros_like(u), np.zeros_like(u)
    u0[:, 0], p0[:, 0] = 1e-3, 2e-3
    axisymmetric = dg.angular_momenta(binary, binary.layout.pack(R, V, u0, p0)).J_modes
    assert np.all(axisymmetric == 0.0)


@pytest.mark.parametrize("pid", ["equal_0p15", "f1Msun_g0p5"])
def test_angular_momentum_is_the_rotation_generator(pid, binaries, unit):
    r"""J is the Noether charge of rotations, written with explicit indices.

    :math:`J_k=\boldsymbol P\cdot(\hat e_k\times\boldsymbol R)+\sum_np_n:\delta_ku_n`.

    :math:`\delta_ku_{ij}=\epsilon_{ikl}u_{lj}+\epsilon_{jkl}u_{il}` rotates both
    indices; nothing here uses ``np.cross`` or the factor 2.
    """
    binary, y = binaries[pid], unit[pid]["y"].T
    R, V, u, p = binary.layout.unpack(y)
    eps = np.zeros((3, 3, 3))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        eps[i, j, k], eps[i, k, j] = 1.0, -1.0
    U, P = to_tensor(u, axis=1), to_tensor(p, axis=1)
    deltas = (np.einsum("ikl,nljs->knijs", eps, U) + np.einsum("jkl,nils->knijs", eps, U))
    J_modes = np.einsum("nijs,knijs->ks", P, deltas)
    J_orb = binary.mu * np.einsum("is,ikl,ls->ks", V, eps, R)
    J = dg.angular_momenta(binary, y)
    scale = np.max(np.abs(J.J_modes))
    np.testing.assert_allclose(J.J_modes, J_modes, rtol=1e-13, atol=1e-14 * scale)
    np.testing.assert_allclose(J.J_orb, J_orb, rtol=1e-14, atol=0)


def test_rotation_covariance(binaries, unit):
    """Energies, rms and the surface bound are invariant; J turns as a vector."""
    binary, y = binaries["unequal_0p15_0p3"], unit["unequal_0p15_0p3"]["y"].T
    rot = _rotation()
    y_rot = _rotate_state(binary, y, rot)
    a, b = dg.energies(binary, y), dg.energies(binary, y_rot)
    for name in ("E_orb", "E_int", "E_total", "E_modes", "per_mode"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), rtol=1e-12,
                                   atol=1e-15 * np.max(np.abs(getattr(a, name))))
    Ja, Jb = dg.angular_momenta(binary, y), dg.angular_momenta(binary, y_rot)
    np.testing.assert_allclose(Jb.J_total, rot @ Ja.J_total, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(Jb.J_modes, rot @ Ja.J_modes, rtol=1e-11, atol=1e-18)
    np.testing.assert_allclose(dg.rms_displacement(binary, y_rot),
                               dg.rms_displacement(binary, y), rtol=1e-13)
    np.testing.assert_allclose(dg.surface_displacement(binary, y_rot)[1],
                               dg.surface_displacement(binary, y)[1], rtol=1e-12)


# ----------------------------------------------------------------------
# 2b. shape identities
# ----------------------------------------------------------------------
@pytest.mark.parametrize("pid", PAIRS)
def test_surface_bound_is_never_below_the_sample(pid, binaries, unit):
    sampled, bound = dg.surface_displacement(binaries[pid], unit[pid]["y"].T)
    assert np.all(sampled <= bound * (1 + 1e-14))
    modes = np.array(binaries[pid].mode_counts) > 0
    assert np.all(bound[modes] > 0) and np.all(bound[~modes] == 0)


def test_surface_bound_is_sharp_and_dominates_dense_sampling():
    r"""Saturation at :math:`\sqrt{17}` and 20000 random directions (audit 53)."""
    n = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    A = 1.5 * np.outer(n, n) - 0.5 * np.eye(3)
    B = np.diag([-2.0, 0.0, 2.0])
    xi = l2_displacement(A[..., None], B[..., None], n[:, None])[:, 0]
    assert np.linalg.norm(xi) == pytest.approx(np.sqrt(17.0), rel=1e-15)
    assert float(surface_bound(A, B)) == pytest.approx(np.sqrt(17.0), rel=1e-15)

    rng = np.random.default_rng(53)
    s = rng.normal(size=(3, 20000))
    s /= np.linalg.norm(s, axis=0)
    worst = 0.0
    for _ in range(20):
        A5, B5 = rng.normal(size=5) * 10 ** rng.uniform(-3, 1), rng.normal(size=5)
        A, B = to_tensor(A5), to_tensor(B5)
        top = np.max(np.linalg.norm(l2_displacement(A[..., None], B[..., None], s), axis=0))
        bound = float(surface_bound(A, B))
        assert top <= bound * (1 + 1e-13)
        worst = max(worst, top / bound)
    assert worst > 0.99


def test_rms_identity_against_the_mass_weighted_integral():
    r""":math:`\int\rho|\boldsymbol\xi|^2d^3r/(MR^2)=\sum_nu_n:u_n/(MR^2)`.

    The integral is done directly: :func:`bintides.density.displacement_field`
    on the model's radial grid times an exact (Gauss-Legendre x uniform)
    angular rule. A single mode has no cross terms, so it checks the angular
    constants :math:`8\pi/15`, :math:`6\cdot8\pi/15` and :math:`K=(8\pi/15)MR^2N`
    (measured 6e-7, set by the radial table). Several modes add the cross terms
    that mode orthogonality drops; GYRE's modes are orthogonal on its grid to
    0.5 % in correlation, which leaves 6e-5 (asserted 2e-4).
    """
    ct, wt = leggauss(6)
    phi = np.arange(12) * 2 * np.pi / 12
    c, f = np.meshgrid(ct, phi, indexing="ij")
    st = np.sqrt(1 - c**2)
    s = np.stack([st * np.cos(f), st * np.sin(f), c]).reshape(3, -1)
    w = (wt[:, None] * np.full(12, 2 * np.pi / 12)[None]).ravel()
    rng = np.random.default_rng(7)
    for (name, kind), tol in ((("MAMS1Msun", "f"), 1e-5), (("MAMS0p15Msun", "all"), 2e-4),
                              (("MAMS0p3Msun", "all"), 2e-4)):
        body = TidalBody.from_star(load_star(name, star_dir=LEGACY_STAR_DIR), kind=kind)
        star = body.star
        weight = body.coupling / body.omega**2
        u = rng.normal(size=(body.n_modes, 5)) * np.maximum(weight, 1e-3 * weight.max())[:, None]
        xi = displacement_field(radial_profiles(body), body.displacement_amplitudes(u),
                                star.x[None, :, None] * s[:, None, :])
        integral = np.trapz(star.rho * star.x**2 * (np.sum(xi**2, axis=0) @ w), star.x)
        binary = Binary(body, TidalBody.point_mass("pm", 1.0, 0.1))
        y = binary.layout.pack(np.array([5.0, 0, 0]), np.zeros(3), u, np.zeros_like(u))
        rms = dg.rms_displacement(binary, y)
        assert rms[1] == 0.0
        assert np.sqrt(integral) / rms[0] == pytest.approx(1.0, abs=tol)


def test_binding_fraction_of_point_masses_is_zero(binaries, unit):
    """Modeless bodies store no energy: 0, also when |U| is unknown (nan)."""
    y = unit["0p15_pointmass"]["y"].T
    fraction = dg.binding_fraction(binaries["0p15_pointmass"], y)
    assert np.all(fraction[1] == 0) and np.all(fraction[0] > 0)
    body = binaries["0p15_pointmass"].body1
    bare = Binary(body, TidalBody.point_mass("bare", 0.15, 0.185))
    assert np.isnan(bare.body2.binding_energy)
    bare_fraction = dg.binding_fraction(bare, y)
    assert np.all(bare_fraction[1] == 0)
    np.testing.assert_array_equal(bare_fraction[0], fraction[0])


def test_enclosure_gap_uses_the_bound(binaries, unit):
    binary, y = binaries["unequal_0p15_0p3"], unit["unequal_0p15_0p3"]["y"].T
    bound = dg.surface_displacement(binary, y)[1]
    expected = np.linalg.norm(y[:3], axis=0) - np.sum((1 + bound) * binary.radii[:, None], axis=0)
    np.testing.assert_allclose(dg.enclosure_gap(binary, y), expected, rtol=1e-15)


def test_quadrupoles_are_stf_and_match_the_mode_sum(binaries, unit):
    binary, y = binaries["unequal_0p15_0p3"], unit["unequal_0p15_0p3"]["y"].T
    Q = dg.quadrupoles(binary, y)
    assert Q.shape == (2, 3, 3, 20)
    np.testing.assert_allclose(np.trace(Q, axis1=1, axis2=2), 0.0, atol=1e-15 * np.abs(Q).max())
    np.testing.assert_array_equal(Q, np.swapaxes(Q, 1, 2))
    comps = np.einsum("aij,Aij...->Aa...", BASIS, Q)
    np.testing.assert_allclose(comps, binary.quadrupole_components(binary.layout.unpack(y)[2]),
                               rtol=1e-14, atol=1e-15 * np.abs(Q).max())


# ----------------------------------------------------------------------
# orbit helpers
# ----------------------------------------------------------------------
def test_osculating_elements_of_kepler_states(binaries, unit):
    binary, z = binaries["equal_0p15"], unit["equal_0p15"]
    a, e = 1.7, 0.35
    M = binary.total_mass
    R = np.array([a * (1 + e), 0, 0])
    V = np.array([0, np.sqrt(M * (1 - e) / (a * (1 + e))), 0])
    el = dg.osculating_elements(binary, R, V)
    assert el["semimajor_axis"] == pytest.approx(a, rel=1e-14)
    assert el["eccentricity"] == pytest.approx(e, rel=1e-14)
    assert el["period"] == pytest.approx(2 * np.pi * np.sqrt(a**3 / M), rel=1e-14)
    assert el["pericentre"] == pytest.approx(a * (1 - e), rel=1e-14)
    assert el["apocentre"] == pytest.approx(a * (1 + e), rel=1e-14)

    rp, v_inf, _ = z["enc_params"].T
    R_enc, V_enc = binary.layout.unpack(z["enc_state"].T)[:2]
    hyp = dg.osculating_elements(binary, R_enc, V_enc)
    np.testing.assert_allclose(hyp["pericentre"], rp, rtol=1e-12)
    np.testing.assert_allclose(hyp["eccentricity"], 1 + rp * v_inf**2 / M, rtol=1e-12)
    hyperbolic = v_inf > 0
    assert hyperbolic.sum() == 3
    for key in ("semimajor_axis", "period", "apocentre"):
        assert np.all(np.isnan(hyp[key][hyperbolic]))


def test_body_positions_are_barycentric(binaries):
    binary = binaries["unequal_0p15_0p3"]
    R = np.random.default_rng(0).normal(size=(3, 6))
    z = dg.body_positions(binary, R)
    np.testing.assert_allclose(z[0] - z[1], R, rtol=1e-15)
    np.testing.assert_allclose(binary.masses[0] * z[0] + binary.masses[1] * z[1], 0, atol=1e-16)


def test_apsidal_advance_of_the_default_bound_run():
    """0.7198502942356 deg per radial period (old rerun metadata); refused on a circle."""
    binary, traj, meta = golden_trajectory("bound_default")
    assert dg.apsidal_advance(traj) == pytest.approx(meta["mean_apsidal_advance_degrees"],
                                                     rel=1e-12)
    _, circle, circle_meta = golden_trajectory("circular_equal")
    assert len(circle_meta["pericenter_times"]) >= 2
    with pytest.raises(ValueError, match="circular"):
        dg.apsidal_advance(circle)
    _, capture, _ = golden_trajectory("capture_default")
    with pytest.raises(ValueError, match="two pericentres"):
        dg.apsidal_advance(capture)


# ----------------------------------------------------------------------
# 3. conservation and the run summary
# ----------------------------------------------------------------------
def test_conservation_against_the_old_metadata():
    """Thinned samples can only lower the drift and the exchange scale (stride 5)."""
    binary, traj, meta = golden_trajectory("bound_default")
    c = dg.conservation(binary, traj)
    assert c.conserved == "H, J_total"
    assert c.energy_reference_scale == pytest.approx(meta["energy_reference_scale"], rel=1e-14)
    assert 0 <= c.energy_error <= meta["max_abs_energy_error"] * (1 + 1e-12)
    assert c.energy_exchange_scale <= meta["energy_exchange_scale"] * (1 + 1e-12)
    assert c.energy_exchange_scale == pytest.approx(meta["energy_exchange_scale"], rel=1e-2)
    assert 0 < c.angular_momentum_error <= meta["relative_angular_momentum_error"] * (1 + 1e-12)
    assert "H, J_total" in c.summary()

    binary, traj, meta = golden_trajectory("contact_infall")
    c = dg.conservation(binary, traj)
    assert c.angular_momentum_scale == 1e-30 and c.angular_momentum_error == 0.0


def test_conservation_without_backreaction_measures_the_orbit():
    binary, traj, _ = golden_trajectory("capture_default", backreaction=False)
    c = dg.conservation(binary, traj)
    assert c.conserved == "E_orb, J_orb"
    E = dg.energies(binary, traj)
    assert c.energy_error == np.max(np.abs(E.E_orb - E.E_orb[0]))


@pytest.mark.parametrize("case", ["bound_default", "capture_default__control",
                                  "contact_infall", "circular_f1Msun_g0p5"])
def test_run_summary_reproduces_the_old_metadata(case):
    binary, traj, meta = golden_trajectory(case)
    summary = dg.run_summary(binary, traj)
    json.dumps(summary, allow_nan=False)
    assert OLD_RUN_KEYS <= set(summary)
    for key in ("label", "model", "star_names", "masses_msun", "radii_rsun", "mode_orders",
                "rtol", "atol", "max_step", "nfev", "accepted_steps", "integration_seconds",
                "termination"):
        assert summary[key] == meta[key], key
    for key in ("time_unit_seconds", "energy_unit_joule", "angular_momentum_unit_si"):
        assert summary[key] == pytest.approx(meta[key], rel=2.5e-16), key
    for key in ("duration_seconds", "E_orb_initial", "E_orb_final", "E_modes_final",
                "E_interaction_final", "pericenter_times", "pericenter_radii_rsun",
                "pericenter_angles"):
        np.testing.assert_allclose(summary[key], meta[key], rtol=1e-13, atol=1e-25,
                                   err_msg=key)
    for key in ("max_mode_binding_fraction", "max_rms_displacement_fraction",
                "max_sampled_surface_displacement", "max_surface_displacement_bound"):
        mine, old = np.array(summary[key]), np.array(meta[key])
        assert np.all(mine <= old * (1 + 1e-13)), key
        np.testing.assert_allclose(mine, old, rtol=0.05, err_msg=key)
    assert summary["minimum_sampled_separation_rsun"] >= meta["minimum_sampled_separation_rsun"]
    assert (summary["minimum_surface_enclosure_gap_rsun"]
            >= meta["minimum_surface_enclosure_gap_rsun"] - 1e-15)
    if "mean_apsidal_advance_degrees" in meta:
        assert summary["mean_apsidal_advance_degrees"] == pytest.approx(
            meta["mean_apsidal_advance_degrees"], rel=1e-12)


def test_summaries_are_strings(binaries, unit):
    binary, y = binaries["equal_0p15"], unit["equal_0p15"]["y"].T
    for obj in (dg.energies(binary, y), dg.energy_rates(binary, y[:, 0]),
                dg.angular_momenta(binary, y)):
        text = obj.summary()
        assert isinstance(text, str) and text.count("\n") >= 2

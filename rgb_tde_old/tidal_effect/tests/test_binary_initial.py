r"""Tests for initial states: general, elliptic, hyperbolic and exactly circular.

The old code's initial states for four star pairs (``goldens/binary/unit__*``)
and its synthetic one-mode stars (``unit__circular_synthetic.npz``) are
reproduced to rounding, including which separations have no circular orbit.
The circular root bracketing is the delicate part: the synthetic cases are the
ones that broke earlier versions (two roots with negative residuals at both
ends of the bracket, a root a hair below the pole, an uncoupled low mode
mistaken for a resonance), and they are all here with their closed-form
frequencies.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.initial import (  # noqa: E402
    circular,
    eccentric,
    encounter,
    from_position_velocity,
    kepler_period,
)
from bintides.system import (  # noqa: E402
    acceleration,
    mode_force,
    static_radial_force,
    static_response,
)
from bintides.types import NoCircularOrbit  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS, needs_legacy_stars  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")
HAVE_STARS = bool(available_stars())
needs_stars = pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")

PAIRS = {
    "equal_0p15": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "all")),
    "unequal_0p15_0p3": (("MAMS0p15Msun", "all"), ("MAMS0p3Msun", "all")),
    "f1Msun_g0p5": (("MAMS1Msun", "f"), ("MAMS0p5Msun", "g")),
    "0p15_pointmass": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "none")),
}

#: The old code's three circular-orbit errors and the reason tags that replace them.
OLD_CIRCULAR_ERRORS = {
    "Circular orbit must be outside contact": "contact",
    "Requested circular branch crosses a mode resonance": "resonance",
    "No weak-tide circular root on the selected branch": "no root",
}


def relative(a, b) -> float:
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(np.asarray(a) - b)) / scale) if scale else float(np.max(np.abs(a)))


def blockwise_error(binary: Binary, a: np.ndarray, b: np.ndarray) -> float:
    """Largest R, V, u, p block error, each relative to that block's size in ``b``."""
    worst = 0.0
    for sl in (binary.layout.R_slice, binary.layout.V_slice,
               binary.layout.u_slice, binary.layout.p_slice):
        scale = np.max(np.abs(b[sl])) if b[sl].size else 0.0
        worst = max(worst, float(np.max(np.abs(a[sl] - b[sl])) / scale) if scale
                    else float(np.max(np.abs(a[sl]), initial=0.0)))
    return worst


@pytest.fixture(scope="module")
def binaries():
    if not HAVE_STARS:
        pytest.skip("GYRE star files absent")
    cache, out = {}, {}
    for pid, specs in PAIRS.items():
        bodies = []
        for name, kind in specs:
            if name not in cache:
                cache[name] = load_star(name)
            bodies.append(TidalBody.from_star(cache[name], kind=kind))
        out[pid] = Binary(*bodies)
    return out


@pytest.fixture(scope="module")
def unequal(binaries):
    return binaries["unequal_0p15_0p3"]


@pytest.fixture(scope="module")
def legacy_binaries():
    """PerTDE bodies used solely by the exact legacy initial-state goldens."""
    if not HAVE_LEGACY_STARS:
        pytest.skip("legacy PerTDE GYRE star files absent")
    cache, out = {}, {}
    for pid, specs in PAIRS.items():
        bodies = []
        for name, kind in specs:
            if name not in cache:
                cache[name] = load_star(name, star_dir=LEGACY_STAR_DIR)
            bodies.append(TidalBody.from_star(cache[name], kind=kind))
        out[pid] = Binary(*bodies)
    return out


def golden(pid: str) -> dict:
    with np.load(os.path.join(GOLDEN, f"unit__{pid}.npz")) as g:
        return {k: g[k] for k in g.files}


# ----------------------------------------------------------------------
# against the old code
# ----------------------------------------------------------------------
@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_general_initial_states_match_old_code(legacy_binaries, pid):
    """from_position_velocity, zero and adiabatic, at the 20 random (R, V)."""
    binary, g = legacy_binaries[pid], golden(pid)
    for modes, key in (("zero", "init_zero"), ("adiabatic", "init_adiabatic")):
        got = np.stack([from_position_velocity(binary, R, V, modes)
                        for R, V in zip(g["R"], g["V"])], axis=1)
        assert blockwise_error(binary, got, g[key].T) < 5e-15


@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_eccentric_and_encounter_states_match_old_code(legacy_binaries, pid):
    binary, g = legacy_binaries[pid], golden(pid)
    for modes, key in (("zero", "ecc_zero"), ("adiabatic", "ecc_adiabatic")):
        got = np.stack([eccentric(binary, a, e, modes) for a, e in zip(g["ecc_a"], g["ecc_e"])],
                       axis=1)
        assert blockwise_error(binary, got, g[key].T) < 5e-15
    got = np.stack([encounter(binary, *params) for params in g["enc_params"]], axis=1)
    assert np.array_equal(got, g["enc_state"].T)


@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_circular_orbits_match_old_code(legacy_binaries, pid):
    """Omega and the driven state where the old code found one; the same failure where it raised.

    Includes the resonance neighbourhoods of pairs B and C (raising just
    below :math:`r_{\\rm res}`, valid just above).
    """
    binary, g = legacy_binaries[pid], golden(pid)
    assert g["circ_ok"].any() and (~g["circ_ok"]).any()
    for r, ok, Omega, state, message in zip(g["circ_sep"], g["circ_ok"], g["circ_omega"],
                                            g["circ_state"], g["circ_error_message"]):
        if ok:
            y0, got = circular(binary, r)
            assert got == pytest.approx(Omega, rel=1e-13)
            assert blockwise_error(binary, y0, state) < 1e-12
        else:
            with pytest.raises(NoCircularOrbit) as info:
                circular(binary, r)
            assert info.value.reason.startswith(OLD_CIRCULAR_ERRORS[str(message)])


def synthetic_binary(z, case: str) -> Binary:
    """Two copies of the old test's synthetic one-mode star (omega already in code units)."""
    mass, radius, U, _ = z[f"{case}__scalars"]
    body = TidalBody(name=f"synthetic-{case}", mass=mass, radius=radius,
                     n_pg=z[f"{case}__n_pg"], omega=z[f"{case}__omega"], norm=z[f"{case}__N"],
                     overlap=z[f"{case}__D"], xi_r_surface=z[f"{case}__xi_r"][:, -1],
                     xi_h_surface=z[f"{case}__xi_h"][:, -1], U_bind=U, kind="all")
    return Binary(body, body)


def _synthetic_cases() -> list:
    path = os.path.join(GOLDEN, "manifest.json")
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return json.load(handle)["unit_synthetic_circular"]["cases"]


SYNTHETIC = _synthetic_cases()


@pytest.mark.parametrize("case", SYNTHETIC, ids=[c["name"] for c in SYNTHETIC])
def test_circular_root_bracketing_on_synthetic_stars(case):
    r"""The Kepler-connected root, against the old code and the closed form.

    ``two_roots``: :math:`F<0` at both ends of the bracket but positive inside;
    the concavity argument still finds the lower root 1.0198472258221
    :math:`\Omega_K`. ``near_pole``: a root :math:`10^{-6}` below the pole.
    ``no_root``: the maximum of :math:`F` is negative. ``uncoupled_low_mode``:
    a :math:`D=0` mode below the resonance is ignored. ``all_uncoupled``:
    exactly Kepler, modes at rest.
    """
    with np.load(os.path.join(GOLDEN, "unit__circular_synthetic.npz")) as z:
        binary = synthetic_binary(z, case["name"])
        separation = float(z[f"{case['name']}__separation"])
        state = z[f"{case['name']}__state"] if case["ok"] else None
        Omega_old = float(z[f"{case['name']}__Omega"]) if case["ok"] else None
    if not case["ok"]:
        with pytest.raises(NoCircularOrbit) as info:
            circular(binary, separation)
        assert info.value.reason.startswith(OLD_CIRCULAR_ERRORS[case["error_message"]])
        assert info.value.separation == separation
        assert info.value.kepler_frequency == pytest.approx(np.sqrt(2.0))
        return
    y0, Omega = circular(binary, separation)
    assert Omega == pytest.approx(Omega_old, rel=1e-14)
    assert Omega == pytest.approx(case["analytic_Omega"], rel=1e-13)
    assert blockwise_error(binary, y0, state) < 1e-12
    if case["name"] == "all_uncoupled":
        assert Omega == np.sqrt(2.0)
        assert np.array_equal(y0[6:], np.zeros(binary.layout.size - 6))


# ----------------------------------------------------------------------
# from_position_velocity
# ----------------------------------------------------------------------
@needs_stars
def test_adiabatic_start_is_the_moving_equilibrium(unequal):
    r""":math:`u` zeroes the mode force; :math:`p={\rm d}u^{\rm ad}/{\rm d}t` along :math:`V`.

    The rate is analytic in the package; a central difference here checks it
    (as the old code's test did, at the same tolerance).
    """
    R, V = np.array([1.7, -1.2, 0.8]), np.array([0.08, 0.29, -0.13])
    y = from_position_velocity(unequal, R, V, "adiabatic")
    R_, V_, u, p = unequal.layout.unpack(y)
    assert np.array_equal(R_, R) and np.array_equal(V_, V)
    force = mode_force(unequal, R, u)
    assert np.max(np.abs(force)) <= 1e-15 * np.max(np.abs(unequal.omega[:, None] ** 2 * u))
    h = 1e-4
    rate = (static_response(unequal, R + h * V) - static_response(unequal, R - h * V)) / (2 * h)
    assert np.allclose(p, rate, rtol=5e-9, atol=5e-9 * np.max(np.abs(p)))
    zero = from_position_velocity(unequal, R, V)
    assert np.array_equal(zero[6:], np.zeros(unequal.layout.size - 6))


@needs_stars
def test_from_position_velocity_validates(unequal):
    contact = unequal.contact_radius
    good_R, good_V = [3 * contact, 0, 0], [0, 0.1, 0]
    with pytest.raises(ValueError, match="modes must be one of"):
        from_position_velocity(unequal, good_R, good_V, "bogus")
    # The option is checked before the geometry (the old code did the reverse).
    with pytest.raises(ValueError, match="modes must be one of"):
        from_position_velocity(unequal, [0.5 * contact, 0, 0], good_V, "bogus")
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        from_position_velocity(unequal, 1.0, good_V)
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        from_position_velocity(unequal, good_R, [0, 1])
    with pytest.raises(ValueError, match="finite"):
        from_position_velocity(unequal, good_R, [0, np.nan, 0])
    for r in (contact, 0.5 * contact):
        with pytest.raises(ValueError, match="not outside contact"):
            from_position_velocity(unequal, [r, 0, 0], good_V)
    assert from_position_velocity(unequal, [np.nextafter(contact, 1), 0, 0], good_V).shape \
        == (unequal.layout.size,)


# ----------------------------------------------------------------------
# eccentric, encounter, kepler_period
# ----------------------------------------------------------------------
@needs_stars
def test_eccentric_starts_at_apocentre_of_the_requested_ellipse(unequal):
    a, e = 4 * unequal.contact_radius, 0.3
    R, V, _, _ = unequal.layout.unpack(eccentric(unequal, a, e, "zero"))
    M = unequal.total_mass
    assert np.array_equal(R, [a * (1 + e), 0, 0]) and V[0] == 0 and V[2] == 0
    E_orb = 0.5 * unequal.mu * V @ V - np.prod(unequal.masses) / np.linalg.norm(R)
    assert E_orb == pytest.approx(-np.prod(unequal.masses) / (2 * a), rel=1e-14)
    assert np.linalg.norm(np.cross(R, V)) == pytest.approx(np.sqrt(M * a * (1 - e**2)), rel=1e-14)


@needs_stars
def test_eccentric_validates(unequal):
    a = 4 * unequal.contact_radius
    for bad_a in (-1.0, 0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="semimajor axis"):
            eccentric(unequal, bad_a, 0.4)
    for bad_e in (-0.1, 1.0, 1.5, np.nan):
        with pytest.raises(ValueError, match="eccentricity"):
            eccentric(unequal, a, bad_e)
    with pytest.raises(ValueError, match="a must be a real number"):
        eccentric(unequal, "4", 0.4)
    with pytest.raises(ValueError, match="not outside contact"):
        eccentric(unequal, 0.4 * unequal.contact_radius, 0.4)
    with pytest.raises(ValueError, match="modes must be one of"):
        eccentric(unequal, a, 0.4, "none")
    # A pericentre inside contact is allowed; only the apocentre must be outside.
    assert eccentric(unequal, 0.8 * unequal.contact_radius, 0.5).shape == (unequal.layout.size,)


@needs_stars
@pytest.mark.parametrize("v_inf", [0.0, 0.05, 0.3])
def test_encounter_has_the_requested_energy_and_angular_momentum(unequal, v_inf):
    r""":math:`E_{\rm orb}=\tfrac12\mu v_\infty^2`, :math:`|R\times V|=h`, incoming, at rest."""
    rp, R0 = 2 * unequal.contact_radius, 15 * unequal.contact_radius
    y = encounter(unequal, rp, v_inf, R0)
    R, V, u, p = unequal.layout.unpack(y)
    M = unequal.total_mass
    E_orb = 0.5 * unequal.mu * V @ V - np.prod(unequal.masses) / np.linalg.norm(R)
    assert E_orb == pytest.approx(0.5 * unequal.mu * v_inf**2, abs=2e-16)
    h = np.sqrt(rp**2 * v_inf**2 + 2 * M * rp)
    assert np.linalg.norm(np.cross(R, V)) == pytest.approx(h, rel=1e-14)
    assert V[0] < 0 and np.array_equal(R, [R0, 0, 0])
    assert not u.any() and not p.any()


@needs_stars
def test_encounter_validates(unequal):
    contact = unequal.contact_radius
    rp, R0 = 2 * contact, 20 * contact
    with pytest.raises(ValueError, match="v_inf must be >= 0"):
        encounter(unequal, rp, -0.1, R0)
    for bad_rp in (contact, 0.5 * contact):
        with pytest.raises(ValueError, match="must exceed the contact radius"):
            encounter(unequal, bad_rp, 0.1, R0)
    for bad_R0 in (rp, 0.5 * rp):
        with pytest.raises(ValueError, match="must exceed rp"):
            encounter(unequal, rp, 0.1, bad_R0)
    for name, args in (("rp", (np.nan, 0.1, R0)), ("v_inf", (rp, np.inf, R0)),
                       ("R0", (rp, 0.1, np.nan))):
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            encounter(unequal, *args)


@needs_stars
def test_kepler_period(unequal):
    a = 5 * unequal.contact_radius
    assert kepler_period(unequal, a) == pytest.approx(
        2 * np.pi * np.sqrt(a**3 / unequal.total_mass), rel=1e-15)
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="semimajor axis"):
            kepler_period(unequal, bad)


# ----------------------------------------------------------------------
# circular
# ----------------------------------------------------------------------
@needs_stars
@pytest.mark.parametrize("factor", [1.05, 2.5, 30.0])
def test_circular_orbit_balances_the_radial_force(binaries, factor):
    r"""The radial residual :math:`\Omega^2R+a_x` vanishes; the modes are in the driven pattern."""
    binary = binaries["equal_0p15"]
    r = factor * binary.contact_radius
    y0, Omega = circular(binary, r)
    R, V, u, p = binary.layout.unpack(y0)
    kepler = np.sqrt(binary.total_mass / r**3)
    assert np.array_equal(R, [r, 0, 0]) and np.array_equal(V, [0, Omega * r, 0])
    a = acceleration(binary, R, u)
    assert abs(Omega**2 * r + a[0]) <= 2e-13 * kepler**2 * r
    assert a[1] == 0 and a[2] == 0
    assert Omega > kepler
    assert np.array_equal(p[:, 2], 2 * Omega * u[:, 1])
    assert not u[:, 2:].any() and not p[:, [0, 1, 3, 4]].any()


@needs_stars
def test_wide_circular_orbit_is_keplerian_to_rounding(unequal):
    r = 1e4 * unequal.contact_radius
    y0, Omega = circular(unequal, r)
    kepler = np.sqrt(unequal.total_mass / r**3)
    assert np.all(np.isfinite(y0))
    assert Omega / kepler == pytest.approx(1.0, abs=2e-13)
    R, _, u, _ = unequal.layout.unpack(y0)
    assert abs(Omega**2 + acceleration(unequal, R, u)[0] / r) <= 2e-13 * kepler**2


def resonance_separation(binary: Binary) -> float:
    r"""Where :math:`2\Omega_K` reaches the lowest coupled mode frequency."""
    omega_min = binary.omega[binary.coupling > 0].min()
    return float((4 * binary.total_mass / omega_min**2) ** (1 / 3))


@needs_stars
@pytest.mark.parametrize("factor", [1.0001, 1.01, 1.5, 4.0])
def test_circular_frequency_satisfies_the_closed_form(unequal, factor):
    r"""THEORY.md's force balance, written out per mode, holds at the returned :math:`\Omega`.

    .. math:: \Omega^2=\Omega_K^2+\frac{9}{8\mu R^8}\sum_nM_{B(n)}^2c_n^2
              \Bigl[\frac1{\omega_n^2}+\frac3{\omega_n^2-4\Omega^2}\Bigr]

    The package never evaluates this sum (it balances the acceleration of the
    driven state), so this is an independent check, also next to the pole.
    """
    r = factor * resonance_separation(unequal)
    _, Omega = circular(unequal, r)
    kepler2 = unequal.total_mass / r**3
    c2M2 = (unequal.coupling * unequal.companion_mass) ** 2
    w2 = unequal.omega**2
    closed = kepler2 + 9 / (8 * unequal.mu * r**8) * np.sum(
        c2M2 * (1 / w2 + 3 / (w2 - 4 * Omega**2)))
    assert Omega**2 == pytest.approx(closed, rel=0, abs=3e-13 * kepler2)
    assert Omega**2 > kepler2


@needs_stars
@pytest.mark.parametrize("factor", [1.5, 3.0, 6.0])
def test_slow_circular_orbit_feels_the_static_tide(unequal, factor):
    r"""Far below resonance the tidal part of :math:`\Omega^2` tends to the static one, from above.

    Static: :math:`\mu\Omega^2R=-F_R`. Per mode the driven response exceeds the
    static one by :math:`\tfrac34x/(1-x)`, :math:`x=(2\Omega/\omega_n)^2`, so
    :math:`0<\Omega^2_{\rm tide}/\Omega^2_{\rm static}-1\le\tfrac34x_{\max}/(1-x_{\max})`.
    """
    r = factor * resonance_separation(unequal)
    _, Omega = circular(unequal, r)
    kepler2 = unequal.total_mass / r**3
    static = -static_radial_force(unequal, r) / (unequal.mu * r) - kepler2
    excess = (Omega**2 - kepler2) / static - 1
    x = (2 * Omega / unequal.omega[unequal.coupling > 0].min()) ** 2
    assert static > 0
    assert 0 < excess <= 0.75 * x / (1 - x)


@needs_stars
def test_circular_without_coupling_or_backreaction_is_kepler(binaries):
    """No coupled mode, or a prescribed orbit: Omega is exactly Kepler's, modes still driven."""
    binary = binaries["unequal_0p15_0p3"]
    r_res = resonance_separation(binary)
    r = 3 * r_res
    kepler = np.sqrt(binary.total_mass / r**3)
    off = Binary(binary.body1, binary.body2, backreaction=False)
    y_off, Omega_off = circular(off, r)
    y_on, _ = circular(binary, r)
    assert Omega_off == kepler
    assert np.any(y_off[6:] != 0)
    point = binaries["0p15_pointmass"].body2
    y0, Omega = circular(Binary(point, point), r)
    assert Omega == np.sqrt(2 * point.mass / r**3) and y0.shape == (6,)
    # the prescribed orbit still refuses the resonance
    with pytest.raises(NoCircularOrbit, match="resonance"):
        circular(off, 0.99 * r_res)
    assert y_on.shape == y_off.shape


@needs_stars
def test_no_circular_orbit_carries_the_numbers(binaries):
    binary = binaries["f1Msun_g0p5"]
    r = 2.0
    with pytest.raises(NoCircularOrbit) as info:
        circular(binary, r)
    exc = info.value
    assert isinstance(exc, ValueError)
    assert exc.separation == r
    assert exc.kepler_frequency == pytest.approx(np.sqrt(binary.total_mass / r**3), rel=1e-15)
    assert exc.reason.startswith("resonance") and "n_pg" in exc.reason
    with pytest.raises(NoCircularOrbit, match="contact"):
        circular(binary, binary.contact_radius)
    for bad in (np.nan, np.inf, 0.0, -1.0):
        with pytest.raises(ValueError) as info:
            circular(binary, bad)
        assert not isinstance(info.value, NoCircularOrbit)

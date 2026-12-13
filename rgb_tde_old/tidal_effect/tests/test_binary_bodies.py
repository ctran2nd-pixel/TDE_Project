r"""Tests for tidal bodies, the binary, the state layout -- and the star data under them.

The first block is the reason this rewrite can be trusted to reproduce the old
code: for all 25 historical stellar models, the body built from pertde's
loader is compared with the old code's converted ``data/<name>.npz``. These
legacy-only checks explicitly select the optional PerTDE folder. Every mismatch
they could show has a known cause and a stated tolerance, so a failure here
separates "the star data changed" from "the dynamics changed" before any
trajectory is compared.

The rest checks identities: the canonical normalisation (mode energy, the
quadrupole sum), invariance under GYRE's arbitrary eigenfunction scaling, the
Love number against pertde's, and the bookkeeping that lays two bodies' modes
out in one state vector.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.bodies import (  # noqa: E402
    Binary,
    TidalBody,
    available_stars,
    load_star,
)
from bintides.stf import field_components, field_rate_components  # noqa: E402
from bintides.types import (  # noqa: E402
    Events,
    IntegrationError,
    NoCircularOrbit,
    StateLayout,
    Trajectory,
)
from pertde.response import love_number  # noqa: E402
from pertde.star import Star  # noqa: E402
from conftest import LEGACY_STAR_DIR, needs_legacy_stars  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
#: The old code's star data, ``<model>__<field>`` for all 25 models.
OLD_STARS = os.path.join(ROOT, "goldens", "binary", "stars.npz")
OLD_MODELS = [str(m) for m in np.load(OLD_STARS)["models"]] if os.path.exists(OLD_STARS) else []


def old_star(name: str) -> dict:
    """The old code's data for one model, keyed by field name."""
    with np.load(OLD_STARS) as data:
        prefix = f"{name}__"
        return {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
HAVE_STARS = bool(available_stars())
EPS = np.finfo(float).eps

needs_stars = pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")


@pytest.fixture(scope="module")
def light():
    """The current 0.15 Msun model, with its complete 21-mode l=2 set."""
    return TidalBody.from_star(load_star("MAMS0p15Msun"))


@pytest.fixture(scope="module")
def sun():
    """The 1 Msun model: g, f and p modes all present."""
    return TidalBody.from_star(load_star("MAMS1Msun"))


# ----------------------------------------------------------------------
# star data against the old code, all 25 models
# ----------------------------------------------------------------------
@needs_legacy_stars
def test_old_data_covers_every_model():
    """The old code shipped 25 converted models, and every one exists as GYRE files."""
    if not OLD_MODELS:
        pytest.skip("goldens/binary/stars.npz absent")
    assert len(OLD_MODELS) == 25
    assert set(OLD_MODELS) <= set(available_stars(LEGACY_STAR_DIR))


@needs_legacy_stars
@pytest.mark.parametrize("name", OLD_MODELS)
def test_body_reproduces_old_star_data(name):
    r"""Mass, radius, :math:`\omega`, :math:`N`, :math:`D`, :math:`|U|` vs the old ``.npz``.

    Tolerances, each from how the number is computed:

    * mass, radius: one IEEE division of the same GYRE value by the same
      constant -- **exact**.
    * :math:`\omega`: :math:`\hat\omega\sqrt{m/r^3}`, the same arithmetic as the
      old converter -- at most 1 ulp (exact on this machine; the ulp allows for
      a different libm ``pow`` where the old data were generated).
    * :math:`N`, :math:`|U|`: trapezoid sums of positive integrands; only the
      order of the unit conversion differs, so the relative error is a few
      :math:`\epsilon` -- ``rtol=1e-15``.
    * :math:`D`: the integrand :math:`\rho x^3(\xi_r+3\xi_h)` oscillates, and a
      high-order mode's overlap is the residue of a large cancellation (down to
      :math:`10^{-5}` of :math:`\int|{\rm integrand}|` here), so a *relative*
      tolerance on :math:`D` is meaningless. The rounding error is bounded by
      :math:`\epsilon` times the absolute integral; we allow
      :math:`50\,\epsilon\int\rho x^3|\xi_r+3\xi_h|\,dx` (measured: up to
      :math:`2\epsilon`).
    * :math:`n_{pg}` and the surface eigenfunctions are copied data -- exact.
    """
    old = old_star(name)
    body = TidalBody.from_star(load_star(name, star_dir=LEGACY_STAR_DIR))
    star = body.star

    assert body.mass == float(old["mass"])
    assert body.radius == float(old["radius"])
    assert np.array_equal(body.n_pg, old["n_pg"])
    np.testing.assert_array_max_ulp(body.omega, old["omega"], maxulp=1)
    assert np.allclose(body.norm, old["N"], rtol=1e-15, atol=0)
    assert np.isclose(body.U_bind, float(old["U"]), rtol=1e-15, atol=0)

    absolute = np.trapz(star.rho * star.x**3 * np.abs(star.xi_r + 3 * star.xi_h),
                        star.x, axis=1)
    assert np.all(np.abs(body.overlap - old["D"]) <= 50 * EPS * absolute)

    assert np.array_equal(body.xi_r_surface, old["xi_r_surface"])
    assert np.array_equal(body.xi_h_surface, old["xi_h_surface"])
    # The supplied GYRE files normalise 4 pi N = 1; the old converter asserted it.
    assert np.allclose(4 * np.pi * body.norm, 1.0, rtol=1e-12, atol=0)


# ----------------------------------------------------------------------
# the pertde loader fallback
# ----------------------------------------------------------------------
@needs_legacy_stars
def test_loader_falls_back_to_mesa_header_and_c1():
    r"""MAMS0p4Msun lacks ``M_star``/``R_star`` and ``M_r``; the loader must recover them.

    Scale from the MESA header (fields 1, 2 of ``<name>.mesa``), enclosed mass
    from :math:`m=x^3/c_1`, exactly as the old converter did -- so the mass and
    :math:`|U|` (which integrates :math:`m`) match its ``.npz``.
    """
    import h5py

    path = os.path.join(LEGACY_STAR_DIR, "MAMS0p4Msun")
    with h5py.File(os.path.join(path, "summary.h5"), "r") as f:
        assert "M_star" not in f and "R_star" not in f     # the case under test
    with h5py.File(os.path.join(path, "detail.l2.n+0.h5"), "r") as f:
        assert "M_r" not in f
        c_1 = np.asarray(f["c_1"][:], dtype=float)
    with open(os.path.join(path, "MAMS0p4Msun.mesa")) as handle:
        header = handle.readline().split()

    star = Star.load(path, use_cache=False)
    assert star.M_star_g == float(header[1])
    assert star.R_star_cm == float(header[2])
    assert np.allclose(star.m, star.x**3 / c_1, rtol=1e-15, atol=0)
    assert abs(star.m[-1] - 1.0) < 1e-6
    old = old_star("MAMS0p4Msun")
    body = TidalBody.from_star(star)
    assert body.mass == float(old["mass"]) == 0.3999999999999999
    assert np.isclose(body.U_bind, float(old["U"]), rtol=1e-15, atol=0)


@needs_stars
def test_c1_fallback_formula_reproduces_M_r_where_both_exist():
    r"""Where a detail file has both, :math:`M_\star x^3/c_1` equals ``M_r``.

    Checks the fallback formula itself on real data, at the :math:`10^{-10}`
    the old converter demanded of the same comparison.
    """
    import h5py

    star = load_star("MAMS1Msun")
    with h5py.File(os.path.join(star.source_dir, "detail.l2.n+0.h5"), "r") as f:
        x, c_1, M_r = (np.asarray(f[k][:], dtype=float) for k in ("x", "c_1", "M_r"))
    assert np.allclose(star.M_star_g * x**3 / c_1, M_r, rtol=1e-10,
                       atol=star.M_star_g * 1e-15)


# ----------------------------------------------------------------------
# the canonical normalisation
# ----------------------------------------------------------------------
@needs_stars
def test_coupling_identity(sun):
    r""":math:`c\,{\rm sgn}(D)\sqrt K=\tfrac{16\pi}{15}MR^2D`: :math:`\sum cu` is THEORY's Q.

    Checked as the free identity, and directly: for random physical amplitudes
    :math:`q`, the canonical sum equals :math:`\tfrac{16\pi}{15}MR^2\sum_nD_nq_n`.
    """
    assert sun.coupling_identity_error() < 1e-14
    q = np.random.default_rng(0).normal(size=(sun.n_modes, 5))
    Q_canonical = sun.quadrupole_components(sun.canonical_coordinates(q))
    Q_theory = (16 * np.pi / 15) * sun.mass * sun.radius**2 * (sun.overlap @ q)
    assert np.allclose(Q_canonical, Q_theory, rtol=1e-13, atol=1e-15 * np.abs(Q_theory).max())


@needs_stars
def test_mode_energy_normalisation(sun):
    r"""The Lagrangian's :math:`\tfrac{4\pi}{15}MR^2N\,\dot q:\dot q` is :math:`\tfrac12p:p`.

    This is the factor THEORY.md fixes with the angular integral
    :math:`\int(q_{ij}s_is_j)^2d\Omega=\tfrac{8\pi}{15}q:q`; a slip of two here
    would rescale every mode energy.
    """
    qdot = np.random.default_rng(1).normal(size=(sun.n_modes, 5))
    p = sun.canonical_coordinates(qdot)
    kinetic = (4 * np.pi / 15) * sun.mass * sun.radius**2 * np.sum(sun.norm[:, None] * qdot**2)
    assert np.isclose(0.5 * np.sum(p**2), kinetic, rtol=1e-14)


@needs_stars
def test_displacement_round_trip(light):
    """u -> q -> u is the identity, for one time and for many."""
    u = np.random.default_rng(2).normal(size=(light.n_modes, 5, 9))
    assert np.allclose(light.canonical_coordinates(light.displacement_amplitudes(u)), u,
                       rtol=1e-14)
    assert np.allclose(light.displacement_amplitudes(u[..., 3]),
                       light.displacement_amplitudes(u)[..., 3], rtol=1e-15)
    with pytest.raises(ValueError):
        light.displacement_amplitudes(np.zeros((light.n_modes + 1, 5)))


def test_zero_overlap_mode_has_positive_sign_and_no_coupling():
    r""":math:`{\rm sgn}(0)=+1`: an unforced mode stays invertible (THEORY.md)."""
    body = TidalBody(name="toy", mass=1.0, radius=1.0, n_pg=[-1, 0], omega=[1.0, 2.0],
                     norm=[0.5, 0.5], overlap=[0.0, -0.3], xi_r_surface=[1.0, 1.0],
                     xi_h_surface=[0.1, 0.1], U_bind=1.5, kind="all")
    assert np.array_equal(body.sign, [1.0, -1.0])
    assert body.coupling[0] == 0.0 and body.coupling[1] > 0
    u = np.ones((2, 5))
    assert np.allclose(body.canonical_coordinates(body.displacement_amplitudes(u)), u)


# ----------------------------------------------------------------------
# normalisation invariance
# ----------------------------------------------------------------------
@needs_stars
def test_rescaling_leaves_couplings_and_deformability_unchanged(sun):
    r"""GYRE's eigenfunction scale is arbitrary: :math:`N\to a^2N`, :math:`D\to aD`.

    :math:`c`, :math:`\lambda`, :math:`D^2/N` and the static quadrupole must not
    move; negative factors flip :math:`{\rm sgn}(D)` and that must not matter
    either. If this fails, an overlap integral has the wrong power of
    :math:`\xi`.
    """
    a = np.random.default_rng(3).uniform(0.3, 3.0, sun.n_modes)
    a[::3] *= -1
    scaled = sun.rescaled(a)
    assert np.allclose(scaled.coupling, sun.coupling, rtol=1e-14, atol=0)
    assert np.isclose(scaled.deformability, sun.deformability, rtol=1e-14)
    assert np.allclose(scaled.overlap_ratio(), sun.overlap_ratio(), rtol=1e-14)
    assert np.array_equal(scaled.sign, sun.sign * np.sign(a))


@needs_stars
def test_rescaling_leaves_the_physical_surface_displacement_unchanged(sun):
    r"""Same canonical :math:`u`, same displacement: :math:`\xi\,q` is invariant.

    :math:`q\to q/a` while :math:`\xi\to a\xi`, so the surface tensors
    :math:`\sum_n\xi_n(1)q_n` agree. The attached star is rescaled consistently,
    so the full eigenfunctions (used for density maps) carry the same factor.
    """
    a = np.random.default_rng(4).uniform(0.3, 3.0, sun.n_modes) * np.where(
        np.arange(sun.n_modes) % 2, -1.0, 1.0)
    scaled = sun.rescaled(a)
    u = np.random.default_rng(5).normal(size=(sun.n_modes, 5))
    for attr in ("xi_r_surface", "xi_h_surface"):
        before = getattr(sun, attr) @ sun.displacement_amplitudes(u)
        after = getattr(scaled, attr) @ scaled.displacement_amplitudes(u)
        assert np.allclose(after, before, rtol=1e-13, atol=1e-15 * np.abs(before).max())
    assert np.allclose(scaled.star.xi_r[:, -1], scaled.xi_r_surface, rtol=1e-15)
    assert np.allclose(scaled.star.norm, sun.star.norm * a**2, rtol=1e-13)


def test_rescaling_refuses_bad_factors(light):
    """Zero or wrongly shaped factors would make the map u <-> q singular."""
    with pytest.raises(ValueError):
        light.rescaled(np.zeros(light.n_modes))
    with pytest.raises(ValueError):
        light.rescaled(np.ones(light.n_modes + 1))


# ----------------------------------------------------------------------
# Love numbers
# ----------------------------------------------------------------------
@needs_stars
@pytest.mark.parametrize("name", ["MAMS0p15Msun", "MAMS1Msun", "MAMS5Msun"])
@pytest.mark.parametrize("kind", ["all", "g", "f", "p"])
def test_k2_equals_pertde_love_number(name, kind):
    r""":math:`k_2=\tfrac32\lambda_{\rm pertde}`: the same mode sum in two unit systems.

    pertde returns :math:`\lambda` in stellar units; here :math:`\lambda` is in
    code units and :math:`k_2=3\lambda/(2R^5)`. Agreement checks the frequency
    conversion (which enters squared) and the :math:`MR^2` in :math:`c^2`.
    """
    star = load_star(name)
    if len(star.mode_indices(kind)) == 0:
        with pytest.raises(ValueError, match="no g modes"):
            TidalBody.from_star(star, kind=kind)
        return
    body = TidalBody.from_star(star, kind=kind)
    assert np.isclose(body.k2, 1.5 * love_number(star, kind=kind), rtol=1e-13, atol=0)


@needs_stars
def test_k2_sanity():
    r"""Physical range of the Love number across the current 28-model collection.

    In the convention :math:`\lambda=\tfrac23k_2R^5/G`, a homogeneous
    incompressible star has the maximum :math:`k_2=3/4`; any centrally
    concentrated star lies below. A fully convective 0.15 Msun star is close to
    an :math:`n=3/2` polytrope, :math:`k_2=0.1433`. The mode families add up,
    :math:`k_2=k_2^g+k_2^f+k_2^p`. The reference values below are for the
    repository's current GYRE collection and its retained mode sets.
    """
    for name in available_stars():
        star = load_star(name)
        body = TidalBody.from_star(star)
        assert 0 < body.k2 < 0.75, name
        parts = sum(TidalBody.from_star(star, kind=k).k2 for k in ("g", "f", "p")
                    if len(star.mode_indices(k)))
        assert np.isclose(parts, body.k2, rtol=1e-12), name
        assert np.isclose(body.deformability, 2 * body.k2 * body.radius**5 / 3, rtol=1e-14)
    light = TidalBody.from_star(load_star("MAMS0p15Msun"))
    assert abs(light.k2 / 0.1433 - 1) < 0.03
    assert np.isclose(light.deformability, 2.1203862239863245e-5, rtol=1e-12)
    assert np.isclose(light.k2, 0.1462737790697091, rtol=1e-12)
    assert np.isclose(TidalBody.from_star(load_star("MAMS1Msun")).k2, 0.01308706385692374,
                      rtol=1e-12)


# ----------------------------------------------------------------------
# kinds and point masses
# ----------------------------------------------------------------------
@needs_stars
def test_mode_families(sun):
    """f is exactly one mode with n_pg = 0; g, f, p partition 'all'; bad names raise."""
    f = TidalBody.from_star(sun.star, kind="f")
    assert f.n_modes == 1 and f.n_pg[0] == 0
    sizes = [len(sun.mode_indices(k)) for k in ("g", "f", "p")]
    assert sum(sizes) == sun.n_modes and min(sizes) >= 1
    with pytest.raises(ValueError, match="unknown mode family"):
        TidalBody.from_star(sun.star, kind="gp")


@needs_stars
def test_an_empty_mode_family_is_refused(light):
    """0.15 Msun is fully convective: no g modes. The old code silently made a point mass."""
    with pytest.raises(ValueError, match="kind='none'"):
        TidalBody.from_star(light.star, kind="g")


@needs_stars
def test_point_mass_bodies(light):
    r"""Two point masses: numbers only (:math:`|U|` unknown), or a star with no modes.

    ``kind="none"`` is the old point-mass control: it keeps the real star's
    mass, radius and :math:`|U|`. Both respond with :math:`\lambda=0` and
    contribute no state.
    """
    bare = TidalBody.point_mass("pm", 0.15, 0.2)
    control = TidalBody.from_star(light.star, kind="none")
    for body in (bare, control):
        assert body.n_modes == 0 and body.is_point_mass
        assert body.deformability == 0.0 and body.k2 == 0.0
        assert body.quadrupole_components(np.zeros((0, 5))).shape == (5,)
    assert np.isnan(bare.binding_energy)
    assert control.U_bind == light.U_bind and control.mass == light.mass
    binary = Binary(light, bare)
    assert binary.n_modes == light.n_modes
    assert binary.layout.size == 6 + 10 * light.n_modes
    two_points = Binary(bare, control)
    assert two_points.n_modes == 0 and two_points.layout.size == 6
    assert np.array_equal(two_points.quadrupole_components(np.zeros((0, 5))), np.zeros((2, 5)))


def test_body_validation_refuses_nonsense():
    """Unphysical inputs raise at construction, with a message naming the problem."""
    good = dict(name="toy", mass=1.0, radius=1.0, n_pg=[0], omega=[1.0], norm=[1.0],
                overlap=[0.1], xi_r_surface=[1.0], xi_h_surface=[0.0], U_bind=1.0, kind="all")
    TidalBody(**good)
    for change, match in [({"mass": -1.0}, "mass"), ({"omega": [0.0]}, "eigenfrequency"),
                          ({"norm": [-1.0]}, "norm"), ({"kind": "q"}, "kind"),
                          ({"kind": "g"}, "family"), ({"U_bind": float("nan")}, "U_bind"),
                          ({"omega": [1.0, 2.0]}, "shape"), ({"n_pg": [0.5]}, "integers"),
                          ({"norm": [[1.0]]}, "1D"), ({"mass": float("inf")}, "mass"),
                          ({"overlap": np.array([0.1 + 1e-3j])}, "complex")]:
        with pytest.raises(ValueError, match=match):
            TidalBody(**{**good, **change})


@needs_stars
def test_bodies_are_immutable(light):
    """Frozen dataclass, read-only arrays: an input that mutates mid-scan is unfindable."""
    with pytest.raises(FrozenInstanceError):
        light.mass = 2.0
    with pytest.raises(ValueError):
        light.omega[0] = 1.0


# ----------------------------------------------------------------------
# the binary
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def unequal():
    """0.15 + 0.3 Msun, f modes only on the second: distinct masses and mode counts."""
    if not HAVE_STARS:
        pytest.skip("GYRE star files absent")
    return Binary(TidalBody.from_star(load_star("MAMS0p15Msun")),
                  TidalBody.from_star(load_star("MAMS0p3Msun"), kind="f"))


def test_binary_derived_quantities(unequal):
    """Masses, reduced mass, contact radius, and body 1's modes first (as the old code)."""
    b1, b2 = unequal.bodies
    assert np.isclose(unequal.mu, b1.mass * b2.mass / (b1.mass + b2.mass), rtol=1e-15)
    assert unequal.contact_radius == b1.radius + b2.radius
    assert unequal.mode_counts == (b1.n_modes, b2.n_modes)
    assert np.array_equal(unequal.owner, [0] * b1.n_modes + [1] * b2.n_modes)
    assert np.array_equal(unequal.omega, np.concatenate([b1.omega, b2.omega]))
    assert np.array_equal(unequal.coupling, np.concatenate([b1.coupling, b2.coupling]))
    assert np.array_equal(unequal.companion_mass,
                          [b2.mass] * b1.n_modes + [b1.mass] * b2.n_modes)
    assert np.allclose(unequal.deformabilities, [b1.deformability, b2.deformability])


def test_each_body_feels_its_companions_mass(unequal):
    r""":math:`\mathcal E_A=M_Bf`: row 0 carries :math:`M_2`, row 1 :math:`M_1`.

    For unequal masses, swapping them is the bug THEORY.md warns about ("these
    mass factors remain distinct for equal stars as well").
    """
    rng = np.random.default_rng(6)
    R, V = rng.normal(size=(3, 5)) * 4, rng.normal(size=(3, 5))
    E, Edot = unequal.tidal_components(R), unequal.tidal_rate(R, V)
    assert E.shape == Edot.shape == (2, 5, 5)
    assert np.allclose(E[0], unequal.masses[1] * field_components(R), rtol=1e-15)
    assert np.allclose(E[1], unequal.masses[0] * field_components(R), rtol=1e-15)
    assert np.allclose(Edot[0], unequal.masses[1] * field_rate_components(R, V), rtol=1e-15)
    assert unequal.tidal_components(R[:, 0]).shape == (2, 5)


def test_binary_quadrupoles_sum_each_bodys_modes(unequal):
    r""":math:`Q_A=\sum_{n\in A}c_nu_n`, batched over time and per sample."""
    u = np.random.default_rng(7).normal(size=(unequal.n_modes, 5, 4))
    Q = unequal.quadrupole_components(u)
    assert Q.shape == (2, 5, 4)
    for A, (body, s) in enumerate(zip(unequal.bodies, unequal.mode_slices)):
        assert np.allclose(Q[A], body.quadrupole_components(u[s]), rtol=1e-14)
    assert np.allclose(unequal.quadrupole_components(u[..., 2]), Q[..., 2], rtol=1e-14)
    with pytest.raises(ValueError):
        unequal.quadrupole_components(u[1:])


def test_backreaction_flag_is_validated(unequal):
    """``backreaction`` is a bool; a truthy string is not silently accepted."""
    assert Binary(*unequal.bodies, backreaction=False).backreaction is False
    with pytest.raises(ValueError):
        Binary(*unequal.bodies, backreaction="no")


def test_spec_round_trip_through_json(unequal):
    """spec -> JSON -> from_spec rebuilds the same system, star files verified."""
    bare = TidalBody.point_mass("pm", 0.5, 0.4)
    for binary in (unequal, Binary(unequal.body1, bare, backreaction=False)):
        spec = json.loads(json.dumps(binary.spec(), allow_nan=False))
        rebuilt = Binary.from_spec(spec)
        assert rebuilt.backreaction == binary.backreaction
        assert rebuilt.summary() == binary.summary()
        for old, new in zip(binary.bodies, rebuilt.bodies):
            for attr in ("n_pg", "omega", "norm", "overlap", "coupling", "xi_r_surface"):
                assert np.array_equal(getattr(old, attr), getattr(new, attr))
        offline = Binary.from_spec(spec, from_files=False)
        assert offline.body1.star is None
        assert np.array_equal(offline.coupling, binary.coupling)


def test_spec_refuses_a_body_the_files_no_longer_describe(unequal):
    """A rescaled body cannot be silently rebuilt as the unscaled one."""
    scaled = unequal.body2.rescaled(np.full(unequal.body2.n_modes, 2.0))
    spec = Binary(unequal.body1, scaled).spec()
    with pytest.raises(ValueError, match="no longer reproduce"):
        Binary.from_spec(spec)
    rebuilt = Binary.from_spec(spec, from_files=False)
    assert np.array_equal(rebuilt.body2.norm, scaled.norm)


# ----------------------------------------------------------------------
# state layout and containers
# ----------------------------------------------------------------------
def test_state_layout_matches_the_old_code():
    r"""Order :math:`(R,V,u,p)`, length :math:`6+10n`, ``u`` row-major ``(n,5)`` per time.

    The same flattening as the old ``BinarySystem.unpack``, so states from old
    goldens can be fed in unchanged.
    """
    layout = StateLayout(3)
    y = np.arange(layout.size, dtype=float)
    R, V, u, p = layout.unpack(y)
    assert layout.size == 36
    assert np.array_equal(R, [0, 1, 2]) and np.array_equal(V, [3, 4, 5])
    assert np.array_equal(u, np.arange(6, 21).reshape(3, 5))
    assert np.array_equal(p, np.arange(21, 36).reshape(3, 5))
    assert np.array_equal(layout.pack(R, V, u, p), y)


def test_state_layout_batched_columns_are_single_states():
    """With time on the last axis, column k of a batch unpacks like state k."""
    layout = StateLayout(2)
    Y = np.random.default_rng(8).normal(size=(layout.size, 6))
    parts = layout.unpack(Y)
    assert [x.shape for x in parts] == [(3, 6), (3, 6), (2, 5, 6), (2, 5, 6)]
    for k in range(6):
        for batch, single in zip(parts, layout.unpack(Y[:, k])):
            assert np.array_equal(batch[..., k], single)
    assert np.array_equal(layout.pack(*parts), Y)
    with pytest.raises(ValueError):
        layout.unpack(Y[:-1])
    with pytest.raises(ValueError):
        layout.pack(parts[0], parts[1], parts[2][:1], parts[3])
    with pytest.raises(ValueError):
        StateLayout(-1)


def test_trajectory_validates_and_unpacks():
    """Shapes, time order and the termination label are checked at construction."""
    layout = StateLayout(1)
    t = np.linspace(0, 1, 5)
    y = np.random.default_rng(9).normal(size=(layout.size, 5)) + 3.0
    traj = Trajectory(t, y, layout, "time_limit", Events.empty(layout.size),
                      solver={"method": "DOP853"}, meta={"label": "toy"})
    assert traj.N == 5 and traj.R.shape == (3, 5) and traj.u.shape == (1, 5, 5)
    assert np.allclose(traj.separation, np.linalg.norm(y[:3], axis=0))
    assert "toy" in traj.summary()
    with pytest.raises(ValueError, match="termination"):
        Trajectory(t, y, layout, "crashed", Events.empty(layout.size))
    with pytest.raises(ValueError, match="increasing"):
        Trajectory(t[::-1], y, layout, "contact", Events.empty(layout.size))
    with pytest.raises(ValueError):
        Events(np.zeros(2), np.zeros((layout.size, 3)))


def test_outcome_types():
    """Physical outcome vs internal error is visible in the exception type."""
    err = NoCircularOrbit(5.0, 0.1, "beyond the first resonance")
    assert isinstance(err, ValueError) and err.separation == 5.0
    assert "resonance" in str(err)
    fail = IntegrationError("step size too small", t=2.0)
    assert isinstance(fail, RuntimeError) and fail.t == 2.0

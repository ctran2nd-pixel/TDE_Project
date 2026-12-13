r"""Tests for the interior reconstruction: displacement, density, surface.

Golden: the old ``visualization/density.py`` renderer for MAMS0p15Msun at an
equilibrium-tide state (``goldens/binary/density__0p15.npz``) and the old
``make_figures.mode_surface`` contours of three example runs
(``figure_contours.npz``). The radial tables, the displacement field, the
material contours and the surface contours agree to rounding. The density-map
checks agree exactly once the old renderer's in-plane inversion is emulated,
and at second order with the full 3-D inversion (see the module docstring of
:mod:`bintides.density`).

Physics: the divergence formula :math:`\xi_r'+2\xi_r/x-6\xi_h/x` against a
finite-difference divergence of the displacement field; first-order mass
conservation, locally
(:math:`\rho_L\det(\partial\boldsymbol x/\partial\boldsymbol r)=\rho_0+O(\xi^2)`)
and globally (the Eulerian mass changes at second order); normalisation
invariance; linear theory refusing unphysical amplitudes.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides import density as dn  # noqa: E402
from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.diagnostics import body_positions, displacement_amplitudes  # noqa: E402
from bintides.units import CodeUnits  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")

pytestmark = pytest.mark.skipif(
    not (HAVE_LEGACY_STARS and os.path.isdir(GOLDEN)),
    reason="legacy PerTDE GYRE star files or binary goldens absent")


@pytest.fixture(scope="module")
def body() -> TidalBody:
    return TidalBody.from_star(load_star("MAMS0p15Msun", star_dir=LEGACY_STAR_DIR))


@pytest.fixture(scope="module")
def profiles(body) -> dn.RadialProfiles:
    return dn.radial_profiles(body)


@pytest.fixture(scope="module")
def gold() -> dict:
    return dict(np.load(os.path.join(GOLDEN, "density__0p15.npz")))


def _random_interior(n: int, seed: int, low=0.1, high=0.9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(3, n))
    return s / np.linalg.norm(s, axis=0) * rng.uniform(low, high, n)


# ----------------------------------------------------------------------
# goldens
# ----------------------------------------------------------------------
def test_amplitudes_and_star_data_are_the_old_ones(body, gold):
    q = body.displacement_amplitudes(gold["u"])
    np.testing.assert_allclose(q, gold["q5"], rtol=1e-14, atol=1e-18)
    np.testing.assert_array_equal(body.star.x, gold["star_r"])
    rho_unit = CodeUnits().to_cgs(1.0, "density")
    assert rho_unit == pytest.approx(gold["rho_unit_g_cm3"], rel=1e-15)


def test_radial_tables_match_the_old_renderer(profiles, gold):
    assert profiles.x.size == 4097 and profiles.x_surface == gold["star_r"][-1]
    for mine, key in ((profiles.xi_r, "xr"), (profiles.xi_h, "xh"),
                      (profiles.divergence, "div")):
        np.testing.assert_allclose(mine[:, ::8], gold[key], rtol=1e-13,
                                   atol=1e-15 * np.abs(gold[key]).max(), err_msg=key)
    np.testing.assert_allclose(profiles.log_rho[::8], gold["logrho"], rtol=0, atol=1e-14)


def test_profile_tensors_match_the_old_nine_profiles(profiles, gold):
    A, B, D = dn.profile_tensors(profiles, gold["q5"])
    mine = np.stack([T[i, j] for T in (A, B, D) for i, j in ((0, 0), (0, 1), (1, 1))])
    np.testing.assert_allclose(mine, gold["profiles"], rtol=1e-13,
                               atol=1e-15 * np.abs(gold["profiles"]).max())


def test_displacement_and_contours_match_the_old_renderer(profiles, body, gold):
    points = np.vstack([gold["points_xy"], np.zeros(200)])
    xi = dn.displacement_field(profiles, gold["q5"], points)
    np.testing.assert_allclose(xi[:2], gold["displacement_xy"], rtol=1e-13, atol=1e-16)
    # the golden tide is out of plane, so the full field has a z part the old code dropped
    assert np.max(np.abs(xi[2])) > 0.1 * np.max(np.abs(xi[:2]))
    for radius, key in ((1.0, "contour_r1"), (0.5, "contour_r0p5")):
        contour = dn.material_contour(profiles, gold["q5"], radius)
        np.testing.assert_allclose(contour[:2].T, gold[key], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(dn.surface_contour(body, gold["q5"], 240),
                               dn.material_contour(profiles, gold["q5"], 1.0), atol=1e-15)


def test_density_checks_match_the_old_renderer(profiles, gold):
    """Exactly with the old in-plane inversion; at second order with the 3-D one."""
    q, X = gold["q5"], dn.equatorial_grid(96, float(gold["extent"]))
    r = X.copy()
    for _ in range(5):
        xi = dn.displacement_field(profiles, q, r)
        xi[2] = 0.0
        r = X - xi
    inside = np.linalg.norm(r, axis=0) <= profiles.x_surface
    div = dn.divergence_field(profiles, q, r)[inside]
    assert np.max(np.abs(div)) == pytest.approx(gold["max_divergence"], rel=1e-13)
    assert np.min(1 - div) == pytest.approx(gold["minimum_density_factor"], rel=1e-14)

    density = dn.density_map(profiles, q, X)
    d = gold["max_divergence"]
    assert abs(density.max_divergence - d) < d**2
    assert abs(density.minimum_density_factor - gold["minimum_density_factor"]) < d**2
    assert density.max_inverse_residual < 1e-6
    assert density.valid.shape == (96, 96) and density.rho.shape == (96, 96)
    assert np.all(density.rho[~density.valid] == 0) and np.all(density.rho[density.valid] > 0)
    rho_cgs = density.rho_cgs()[density.valid]
    assert 0 < rho_cgs.min() < 1e-2 and 50 < rho_cgs.max() < 210      # surface to centre, g/cm^3


def test_in_plane_tides_stay_in_the_plane(profiles, gold):
    q = gold["q5"].copy()
    q[:, 3:] = 0.0                                   # no xz, yz components
    density = dn.density_map(profiles, q, dn.equatorial_grid(48))
    assert np.all(density.material[2] == 0.0)


def test_figure_contours_match_make_figures(gold):
    """``positions + R_A/R_1 (s + xi)``: the old figure's deformed surfaces."""
    z = np.load(os.path.join(GOLDEN, "figure_contours.npz"))
    checked = 0
    for case in ("bound_default", "capture_default", "bound_unequal"):
        traj = np.load(os.path.join(GOLDEN, f"traj__{case}.npz"))
        meta = json.loads(str(traj["meta_json"]))
        binary = Binary(*(TidalBody.from_star(load_star(n, star_dir=LEGACY_STAR_DIR), kind="all")
                          for n in meta["star_names"]))
        R_star = float(z[f"{case}__R_star"])
        for key in (k[:-len("__contours")] for k in z.files
                    if k.startswith(case + "__i") and k.endswith("__contours")):
            index = int(key.split("__i")[1])
            hit = np.flatnonzero(traj["sample_indices"] == index)
            if not hit.size:
                continue                             # thinned away in the trajectory golden
            y = traj["y"][:, hit[0]]
            centres = body_positions(binary, y[:3]) / R_star
            np.testing.assert_allclose(centres, z[f"{key}__positions"], rtol=1e-14, atol=1e-16)
            for A, q in enumerate(displacement_amplitudes(binary, y)):
                contour = (centres[A][:, None] + binary.radii[A] / R_star
                           * dn.surface_contour(binary.bodies[A], q, 181))
                np.testing.assert_allclose(contour.T, z[f"{key}__contours"][A],
                                           rtol=1e-13, atol=1e-14)
            checked += 1
    assert checked == 11


# ----------------------------------------------------------------------
# physics
# ----------------------------------------------------------------------
def test_divergence_formula_against_finite_differences(profiles, gold):
    r""":math:`\xi_r'+2\xi_r/x-6\xi_h/x` is the divergence of the field (the 2 and the 6).

    Central differences of :func:`displacement_field`; agreement 2e-4 relative,
    set by the linear lookup in the radial table.
    """
    P, h = _random_interior(400, 1, 0.05, 0.95), 1e-6
    fd = sum((dn.displacement_field(profiles, gold["q5"], P + h * e[:, None])[i]
              - dn.displacement_field(profiles, gold["q5"], P - h * e[:, None])[i]) / (2 * h)
             for i, e in enumerate(np.eye(3)))
    div = dn.divergence_field(profiles, gold["q5"], P)
    assert np.max(np.abs(fd - div)) < 1e-3 * np.max(np.abs(div))


def test_local_mass_conservation_is_second_order(profiles, gold):
    r""":math:`\rho_L\,\det(I+\nabla\boldsymbol\xi)/\rho_0-1=O(\xi^2)`.

    The residual quadruples when the amplitude doubles.
    """
    P, h = _random_interior(300, 5), 1e-6
    rho0 = dn.lagrangian_density(profiles, np.zeros_like(gold["q5"]), P)
    residuals = []
    for scale in (1.0, 2.0):
        q = scale * gold["q5"]
        G = np.stack([(dn.displacement_field(profiles, q, P + h * e[:, None])
                       - dn.displacement_field(profiles, q, P - h * e[:, None])) / (2 * h)
                      for e in np.eye(3)], axis=1)
        J = np.linalg.det(np.moveaxis(np.eye(3)[:, :, None] + G, -1, 0))
        residuals.append(np.max(np.abs(dn.lagrangian_density(profiles, q, P) * J / rho0 - 1)))
        div = np.max(np.abs(dn.divergence_field(profiles, q, P)))
        assert residuals[-1] < 2 * div**2
    assert residuals[1] / residuals[0] == pytest.approx(4.0, rel=0.1)


def test_eulerian_mass_changes_at_second_order(profiles, body, gold):
    """The mass of the density map on a 40^3 grid: dM/M scales as amplitude squared."""
    size, extent = 40, 1.08
    c = (np.arange(size) + 0.5) / size * 2 * extent - extent
    X = np.stack(np.meshgrid(c, c, c, indexing="ij"))
    volume = (2 * extent / size) ** 3 * body.radius**3
    m0 = np.sum(dn.density_map(profiles, np.zeros_like(gold["q5"]), X).rho) * volume
    assert m0 == pytest.approx(body.mass, rel=2e-3)
    change = [np.sum(dn.density_map(profiles, s * gold["q5"], X).rho) * volume / m0 - 1
              for s in (1.0, 2.0)]
    assert abs(change[0]) < 2e-3
    assert change[1] / change[0] == pytest.approx(4.0, rel=0.05)


def test_fields_are_invariant_under_eigenfunction_rescaling(body, gold):
    """GYRE's arbitrary scale cancels between xi_n and q_n (same canonical u)."""
    factors = np.linspace(-3.0, 0.2, body.n_modes)
    factors[factors == 0] = 0.5
    rescaled = body.rescaled(factors)
    u = gold["u"]
    q, q_rescaled = body.displacement_amplitudes(u), rescaled.displacement_amplitudes(u)
    P = _random_interior(50, 2, 0.0, 1.1)
    np.testing.assert_allclose(dn.displacement_field(rescaled, q_rescaled, P),
                               dn.displacement_field(body, q, P), rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(dn.lagrangian_density(rescaled, q_rescaled, P),
                               dn.lagrangian_density(body, q, P), rtol=1e-11)
    np.testing.assert_allclose(dn.surface_contour(rescaled, q_rescaled),
                               dn.surface_contour(body, q), rtol=1e-13, atol=1e-16)


def test_linear_theory_refuses_unphysical_amplitudes(profiles, gold):
    r"""A p3 mode at q = 2.5e-3 compresses the envelope past 1 - div xi = 0.

    The density is checked before the inverse (as in the old renderer): where
    :math:`\nabla\cdot\xi\sim1` the map folds, so the two fail together.
    """
    X = dn.equatorial_grid(32)
    q = np.zeros_like(gold["q5"])
    q[3, 1] = 2.5e-3
    with pytest.raises(ValueError, match="nonpositive"):
        dn.density_map(profiles, q, X)
    loose = dn.density_map(profiles, q, X, check=False)
    assert loose.minimum_density_factor <= 0
    with pytest.raises(ValueError, match="insufficiently converged"):
        dn.density_map(profiles, gold["q5"], X, iterations=1)
    assert "max |div xi|" in dn.density_map(profiles, gold["q5"], X).summary()


def test_lagrangian_density_inside_and_outside(profiles, gold):
    q = gold["q5"]
    P = np.array([[0.3, 0.0, 1.05], [0.2, 0.4, 0.0], [0.1, -0.2, 0.0]])
    rho = dn.lagrangian_density(profiles, q, P)
    rho0 = np.exp(profiles.sample(profiles.log_rho[None], np.linalg.norm(P, axis=0))[0])
    div = dn.divergence_field(profiles, q, P)
    np.testing.assert_allclose(rho[:2], (rho0 * (1 - div))[:2], rtol=1e-15)
    assert rho[2] == 0.0


def test_grid_and_validation(body, profiles):
    grid = dn.equatorial_grid(4, 1.0)
    assert grid.shape == (3, 4, 4)
    np.testing.assert_allclose(grid[0, 0], [-0.75, -0.25, 0.25, 0.75])
    np.testing.assert_allclose(grid[1, :, 0], [0.75, 0.25, -0.25, -0.75])
    assert np.all(grid[2] == 0)
    with pytest.raises(ValueError, match="shape"):
        dn.displacement_field(profiles, np.zeros((3, 5)), grid)
    with pytest.raises(ValueError, match=r"\(3, \.\.\.\)"):
        dn.displacement_field(profiles, np.zeros((body.n_modes, 5)), np.zeros((2, 4)))
    with pytest.raises(ValueError, match="samples"):
        dn.surface_contour(body, np.zeros((body.n_modes, 5)), 1)
    with pytest.raises(TypeError):
        dn.displacement_field("MAMS0p15Msun", np.zeros((body.n_modes, 5)), grid)
    recorded = TidalBody.from_spec(body.spec(), from_files=False)
    with pytest.raises(ValueError, match="no stellar model"):
        dn.radial_profiles(recorded)
    q = np.random.default_rng(0).normal(size=(body.n_modes, 5)) * 1e-3
    np.testing.assert_array_equal(dn.surface_contour(recorded, q), dn.surface_contour(body, q))
    point = TidalBody.from_star(load_star("MAMS0p15Msun", star_dir=LEGACY_STAR_DIR), kind="none")
    empty = dn.radial_profiles(point)
    assert np.all(dn.displacement_field(empty, np.zeros((0, 5)), grid) == 0)
    assert "11 modes" in profiles.summary()

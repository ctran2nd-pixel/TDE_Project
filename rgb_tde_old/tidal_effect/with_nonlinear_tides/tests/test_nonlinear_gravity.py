"""Independent analytic checks of cubic self-gravity matching."""

from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.polynomial import Polynomial
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides.nonlinear_gravity import gravity_couplings


def _over_r(polynomial, power=1):
    """Divide a polynomial known to have the specified central zero."""
    coefficients = polynomial.coef
    assert_allclose(coefficients[:power], 0, atol=1e-12)
    return Polynomial(coefficients[power:] if len(coefficients) > power else [0.0])


def _exact_local_gravity(density, radial, horizontal):
    """Integrate the differentiated local formula exactly for polynomials.

    This reference differentiates analytic potentials. Production instead uses
    derivative-free cumulative displacement integrals. Density and its slope
    vanish at R=1 in the fixtures, so no distributional surface terms occur.
    """
    r = Polynomial([0, 1])
    mass = 4 * np.pi * (density * r**2).integ()
    background_first = _over_r(mass, 2)
    background_third = background_first.deriv(2)
    background_mixed = _over_r(background_first.deriv() - _over_r(background_first))
    potential = []
    for u, v in zip(radial, horizontal):
        source = -_over_r((r**2 * density * u).deriv(), 2) + 6 * _over_r(density * v)
        assert_allclose(source.coef[:2], 0, atol=1e-12)
        phi = Polynomial([0.0])
        for j in range(2, len(source.coef)):
            phi += source.coef[j] * (r**2 / j + (1 / (j + 5) - 1 / j) * r**(j + 2))
        potential.append(-4 * np.pi * phi / 5)

    count = len(radial)
    result = np.empty((count, count, count))
    for a in range(count):
        for b in range(count):
            for c in range(count):
                u, v = radial, horizontal
                integrand = background_third * u[a] * u[b] * u[c]
                integrand += 3 * background_mixed * (
                    u[a] * v[b] * v[c] + v[a] * u[b] * v[c] + v[a] * v[b] * u[c]
                )
                for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                    phi = potential[k]
                    integrand += u[i] * u[j] * phi.deriv(2)
                    integrand += 3 * (u[i] * v[j] + v[i] * u[j]) * (
                        _over_r(phi.deriv()) - _over_r(phi, 2)
                    )
                    integrand += v[i] * v[j] * (
                        3 * _over_r(phi.deriv()) + 9 * _over_r(phi, 2)
                    )
                primitive = (density * r**2 * integrand).integ()
                result[a, b, c] = np.sqrt(30 / np.pi) / 7 * (primitive(1) - primitive(0))
    return result


class GravityCouplingTests(unittest.TestCase):
    def test_finite_density_surface_matches_exact_affine_sphere(self):
        # xi = grad(r^2 Y20) is an affine traceless deformation. For any
        # spherical profile K000 = 3/(2*pi) * int(Y20^3) * W0.
        radius = np.linspace(0, 1, 1601)
        density = np.full_like(radius, 0.7)
        result = gravity_couplings(radius, density, (2 * radius)[None], radius[None])
        binding = -16 * np.pi**2 * 0.7**2 / 15
        expected = np.sqrt(30 / np.pi) / 7 * 3 * binding / (2 * np.pi)
        assert_allclose(result[0, 0, 0], expected, rtol=2e-6)

    def test_density_interface_and_vacuum_surface_are_both_included(self):
        core_radius, inner_density, outer_density = 0.43, 1.2, 0.2
        inner = np.linspace(0, core_radius, 801)
        outer = np.linspace(core_radius, 1, 1001)
        radius = np.concatenate((inner, outer))
        density = np.concatenate((np.full_like(inner, inner_density), np.full_like(outer, outer_density)))
        result = gravity_couplings(radius, density, (2 * radius)[None], radius[None])
        binding = -16 * np.pi**2 / 3 * (
            inner_density**2 * core_radius**5 / 5
            + outer_density**2 * (1 - core_radius**5) / 5
            + outer_density * (inner_density - outer_density) * core_radius**3 * (1 - core_radius**2) / 2
        )
        expected = np.sqrt(30 / np.pi) / 7 * 3 * binding / (2 * np.pi)
        assert_allclose(result[0, 0, 0], expected, rtol=3e-6)

    def test_independent_analytic_local_formula_and_grid_convergence(self):
        r = Polynomial([0, 1])
        density = (1 - r**2)**2
        radial = [2 * r + 0.3 * r**3, 1.4 * r - 0.2 * r**3]
        horizontal = [r - 0.2 * r**3, 0.7 * r + 0.15 * r**3]
        exact = _exact_local_gravity(density, radial, horizontal)
        errors = []
        for points in (201, 401, 801):
            grid = np.linspace(0, 1, points)
            actual = gravity_couplings(
                grid, density(grid), np.array([u(grid) for u in radial]),
                np.array([v(grid) for v in horizontal]),
            )
            errors.append(np.linalg.norm(actual - exact))
        assert_allclose(actual, exact, rtol=3e-5, atol=2e-9)
        self.assertGreater(errors[0] / errors[1], 3.8)
        self.assertGreater(errors[1] / errors[2], 3.8)

    def test_trilinearity_permutation_symmetry_and_unit_scaling(self):
        radius = np.linspace(0, 1, 401)
        density = (1 - radius**2)**2
        u = np.array([2 * radius + radius**3 / 4, 2 * radius - radius**3 / 3])
        v = np.array([radius - radius**3 / 7, radius + radius**3 / 5])
        original = gravity_couplings(radius, density, u, v)
        factors = np.array([-2.3, 0.4])
        scaled = gravity_couplings(radius, density, factors[:, None] * u, factors[:, None] * v)
        assert_allclose(scaled, original * np.einsum("a,b,c->abc", factors, factors, factors), rtol=3e-14)
        assert_allclose(original, original.transpose(1, 0, 2), rtol=0, atol=0)
        assert_allclose(original, original.transpose(2, 1, 0), rtol=0, atol=0)
        # Length rescaling at fixed density and homologously scaled physical
        # displacements changes gravity's energy scale by length**5.
        length = 3.2
        changed = gravity_couplings(length * radius, density, length * u, length * v)
        assert_allclose(changed, length**5 * original, rtol=2e-14)
        assert_allclose(gravity_couplings(radius, 1.7 * density, u, v), 1.7**2 * original, rtol=2e-14)

    def test_missing_center_is_closed_explicitly(self):
        radius = np.linspace(0, 1, 201)
        density = (1 - radius**2)**2
        u, v = (2 * radius)[None], radius[None]
        missing = gravity_couplings(radius[1:], density[1:], u[:, 1:], v[:, 1:])
        closed_density = density.copy()
        closed_density[0] = density[1]
        explicit = gravity_couplings(radius, closed_density, u, v)
        assert_allclose(missing, explicit, rtol=0, atol=0)

    def test_invalid_profiles_and_empty_mode_set(self):
        radius = np.array([0.0, 0.5, 1.0])
        density = np.ones(3)
        u, v = (2 * radius)[None], radius[None]
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            gravity_couplings(radius, -density, u, v)
        with self.assertRaisesRegex(ValueError, "real"):
            gravity_couplings(radius, density, u.astype(complex), v)
        with self.assertRaisesRegex(ValueError, "center"):
            gravity_couplings(radius, density, u + 1, v)
        with self.assertRaisesRegex(ValueError, "continuous"):
            gravity_couplings([0, 0.5, 0.5, 1], [1, 1, 0.5, 0.5], [[0, 1, 1.2, 2]], [[0, 0.5, 0.5, 1]])
        empty = gravity_couplings(radius, density, np.empty((0, 3)), np.empty((0, 3)))
        self.assertEqual(empty.shape, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()

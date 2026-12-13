"""Independent affine-map checks for sampled material deformation metrics."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides.star import Star
from binary_tides.tensors import BASIS
from binary_tides.validity import deformation_metrics, _angular_gradient_matrices


def affine_star():
    """A unit-degree radial profile gives an exactly affine material map."""
    x = np.linspace(0, 1, 47)
    mass, radius = 2.0, 3.0
    density = np.full_like(x, 3 * mass / (4 * np.pi * radius**3))
    radial = 2 * x[None, :]
    horizontal = x[None, :]
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    norm = radius**3 / mass * trapezoid(density * x**2 * (radial**2 + 6*horizontal**2), x)
    overlap = radius**3 / mass * trapezoid(density * x**3 * (radial + 3*horizontal), x)
    return Star(
        "affine-check", mass, radius, np.array([1.0]), np.array([0]),
        norm, overlap, 0.6, 1.0, x, density, radial, horizontal,
    )


class NonlinearValidityTests(unittest.TestCase):
    def test_nonaffine_cartesian_gradient_matches_displacement_difference(self):
        # This exercises the four separate radial/angular terms which cancel
        # to a constant matrix in the affine tests below.
        polar = np.polynomial.legendre.leggauss(3)[0][0]
        azimuth = 2*np.pi/3
        direction = np.array([np.sqrt(1-polar**2)*np.cos(azimuth),
                              np.sqrt(1-polar**2)*np.sin(azimuth), polar])
        radius = .61
        coordinate = radius*direction
        components = np.array([.4, -.1, .6, .2, -.5])
        tensor = np.einsum("a,aij->ij", components, BASIS)
        angular = _angular_gradient_matrices(3)[:, 2]
        f, h = .4*radius+.7*radius**3, .2*radius-.3*radius**3
        coefficients = np.array([.4+2.1*radius**2, .2-.9*radius**2, f/radius, h/radius])
        expected = np.einsum("k,kaij,a->ij", coefficients, angular, components)

        def displacement(position):
            r = np.linalg.norm(position)
            n = position/r
            c = np.sqrt(15/(8*np.pi))
            scalar = n@tensor@n
            return (.4*r+.7*r**3)*c*scalar*n + (.2*r-.3*r**3)*2*c*(tensor@n-scalar*n)

        step = 1e-6
        measured = np.column_stack([
            (displacement(coordinate+step*e)-displacement(coordinate-step*e))/(2*step)
            for e in np.eye(3)
        ])
        assert_allclose(expected, measured, rtol=2e-9, atol=4e-11)

    def test_affine_strain_and_jacobian_are_analytic_at_finite_amplitude(self):
        star = affine_star()
        u = np.array([[[0., 0., 0., 0., 0.]], [[.12, -.07, .09, .03, -.04]]])
        alpha = 2*np.sqrt(15/(8*np.pi)) / (star.radius*np.sqrt(star.mass*star.N[0]))
        gradient = alpha*np.einsum("ta,aij->tij", u[:, 0], BASIS)
        expected_strain = np.linalg.svd(gradient, compute_uv=False)[:, 0]
        expected_jacobian = np.linalg.det(np.eye(3)+gradient)
        result = deformation_metrics(star, u, radial_samples=7, angular_order=3)
        assert_allclose(result["max_strain_sampled"], expected_strain, atol=3e-15, rtol=2e-14)
        assert_allclose(result["min_jacobian_sampled"], expected_jacobian, atol=3e-15, rtol=2e-14)
        self.assertEqual(result["radial_sample_count"], 7)
        self.assertEqual(result["angular_sample_count"], 24)

    def test_material_inversion_is_reported_without_clipping(self):
        star = affine_star()
        alpha = 2*np.sqrt(15/(8*np.pi)) / (star.radius*np.sqrt(star.mass*star.N[0]))
        u = np.zeros((1, 5))
        u[0, 0] = -np.sqrt(6)/alpha  # gradient = diag(1,1,-2).
        result = deformation_metrics(star, u, radial_samples=None, angular_order=4)
        self.assertAlmostEqual(float(result["max_strain_sampled"]), 2, delta=4e-14)
        self.assertAlmostEqual(float(result["min_jacobian_sampled"]), -4, delta=5e-13)

    def test_eigenfunction_scaling_and_interface_sides_preserve_affine_metrics(self):
        star = affine_star()
        u = np.array([[.07, .11, -.04, .13, -.09]])
        reference = deformation_metrics(star, u, radial_samples=None)
        changed = replace(star, N=4*star.N, D=-2*star.D, xi_r=-2*star.xi_r, xi_h=-2*star.xi_h)
        rescaled = deformation_metrics(changed, u, radial_samples=None)
        # Duplicate one interior point to represent the two sides of an interface.
        index = np.r_[np.arange(24), np.arange(23, 47)]
        interface = replace(star, r=star.r[index], rho=star.rho[index],
                            xi_r=star.xi_r[:, index], xi_h=star.xi_h[:, index])
        duplicated = deformation_metrics(interface, u, radial_samples=5)
        for key in ("max_strain_sampled", "min_jacobian_sampled"):
            assert_allclose(rescaled[key], reference[key], rtol=0, atol=0)
            assert_allclose(duplicated[key], reference[key], rtol=2e-14, atol=4e-15)

    def test_empty_modes_and_invalid_sampling(self):
        star = affine_star()
        empty = replace(star, omega=star.omega[:0], n_pg=star.n_pg[:0], N=star.N[:0],
                        D=star.D[:0], xi_r=star.xi_r[:0], xi_h=star.xi_h[:0])
        result = deformation_metrics(empty, np.empty((3, 0, 5)))
        assert_allclose(result["max_strain_sampled"], np.zeros(3), atol=0)
        assert_allclose(result["min_jacobian_sampled"], np.ones(3), atol=0)
        for keyword, value in [("radial_samples", 1), ("radial_samples", 3.5),
                               ("angular_order", 1), ("angular_order", True)]:
            with self.assertRaises(ValueError):
                deformation_metrics(star, np.zeros((1, 5)), **{keyword: value})


if __name__ == "__main__":
    unittest.main()

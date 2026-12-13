"""Independent material-energy checks of pressure coefficient matching."""

from decimal import Decimal, localcontext
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides.nonlinear_pressure import pressure_couplings


def integrate(values, radius):
    spacing = np.diff(radius)
    return np.sum((values[:-1] + values[1:]) * spacing / 2)


class PressureCouplingTests(unittest.TestCase):
    def test_affine_shear_sign_normalization_and_permutations(self):
        radius = np.linspace(0, 1, 37) ** 1.7
        pressure = 1 - radius**2
        scale = np.array([0.2, -0.7, 1.3])
        radial = 2 * scale[:, None] * radius
        horizontal = scale[:, None] * radius
        k = pressure_couplings(radius, pressure, 1.7, 0.13, radial, horizontal)
        c = np.sqrt(15 / (8 * np.pi))
        # xi = 2 c scale T_20 x gives a constant, divergence-free gradient.
        # K_abc = -2 tr(A_a A_b A_c) integral(p dV).
        expected = -2 * (2 * c) ** 3 * 4 * np.pi * integrate(pressure * radius**2, radius)
        expected *= np.einsum("a,b,c->abc", scale, scale, scale)
        assert_allclose(k, expected, rtol=3e-14, atol=3e-14)
        for axes in permutations(range(3)):
            np.testing.assert_array_equal(k, k.transpose(axes))

    def test_compressible_field_retains_variable_gamma_derivative(self):
        radius = np.linspace(0, 1, 43) ** 1.3
        pressure = 1 - radius**2
        gamma = 1.4 + 0.4 * radius
        derivative = -0.2 + 0.35 * radius
        radial = radius[None, :]
        horizontal = np.zeros_like(radial)
        k = pressure_couplings(radius, pressure, gamma, derivative, radial, horizontal)
        # xi = Y_20 x: tr(A)=3Y, tr(A^2)=3Y^2, tr(A^3)=3Y^3.
        gaunt = np.sqrt(5 / np.pi) / 7
        coefficient = 27 * (gamma**2 - gamma + derivative) + 6
        expected = -np.sqrt(6) * gaunt * integrate(pressure * radius**2 * coefficient, radius)
        assert_allclose(k[0, 0, 0], expected, rtol=4e-14)
        zero_derivative = pressure_couplings(radius, pressure, gamma, 0.0, radial, horizontal)
        change = -np.sqrt(6) * gaunt * integrate(pressure * radius**2 * 27 * derivative, radius)
        assert_allclose(k[0, 0, 0] - zero_derivative[0, 0, 0], change, atol=3e-14)

    def test_nonuniform_radial_refinement_converges_to_continuum(self):
        # xi = r^3 Y_20 n = c (x.T T_20 x) x is a smooth cubic field.
        # The gradient eigenvalues are r^2 Y times (3,1,1), hence the
        # Gamma=2 pressure bracket is 348 r^6 Y^3.
        gaunt = np.sqrt(5 / np.pi) / 7
        exact = -np.sqrt(6) * gaunt * 348 * (1 / 9 - 1 / 11)
        errors = []
        for size in (33, 65, 129):
            radius = np.linspace(0, 1, size) ** 1.4
            radial = radius[None, :] ** 3
            k = pressure_couplings(radius, 1 - radius**2, 2.0, 0.0, radial, radial * 0)
            errors.append(abs(k[0, 0, 0] - exact))
        self.assertLess(errors[-1] / abs(exact), 1e-3)
        self.assertLess(errors[1], errors[0] / 3.5)
        self.assertLess(errors[2], errors[1] / 3.5)

    def test_exact_material_energy_mixed_derivative(self):
        # Independent high-precision differencing of det(I+sum(q A)) inside
        # U, without using the cubic pressure formula or its angular helper.
        radius = np.linspace(0, 1, 17)
        profile = 1 - radius**2
        a = np.array([0.4, -0.8, 0.9])
        b = np.array([0.3, 0.2, -0.4])
        rho = 1.4
        p2, p53 = rho**2, (2 / 3) * rho ** (5 / 3)
        pressure = profile * (p2 + p53)
        gamma = (2 * p2 + (5 / 3) * p53) / (p2 + p53)
        derivative = (4 * p2 + (25 / 9) * p53) / (p2 + p53) - gamma**2
        k = pressure_couplings(
            radius, pressure, gamma, derivative, a[:, None] * radius, b[:, None] * radius
        )
        mu, weights = np.polynomial.legendre.leggauss(10)
        tensor = np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6)
        c = np.sqrt(15 / (8 * np.pi))

        def determinant(matrix):
            return (
                matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
            )

        with localcontext() as context:
            context.prec = 80
            d = Decimal
            h = d("1e-12")
            rho_decimal = d(7) / 5
            p2_decimal = rho_decimal**2
            p53_decimal = d(2) / 3 * rho_decimal ** (d(5) / 3)
            angular_derivative = d(0)
            for cosine, weight in zip(mu, weights):
                n = np.array([np.sqrt(1 - cosine**2), 0, cosine])
                harmonic = c * n @ tensor @ n
                g = 2 * c * (tensor @ n - (n @ tensor @ n) * n)
                # For u=a*r, v=b*r: xi=(a-2b)Y*x+2*c*b*T*x.
                matrices = np.array([
                    (aa - 2 * bb) * (harmonic * np.eye(3) + np.outer(n, g)) + 2 * c * bb * tensor
                    for aa, bb in zip(a, b)
                ])
                matrices = [[[d(str(value)) for value in row] for row in matrix] for matrix in matrices]
                finite_difference = d(0)
                for signs in product((-1, 1), repeat=3):
                    mapping = [[
                        d(i == j) + h * sum(signs[m] * matrices[m][i][j] for m in range(3))
                        for j in range(3)
                    ] for i in range(3)]
                    jacobian = determinant(mapping)
                    energy = p2_decimal / jacobian + (d(3) / 2) * p53_decimal * jacobian ** (-d(2) / 3)
                    finite_difference += d(np.prod(signs).item()) * energy
                angular_derivative += d(str(weight)) * finite_difference / (8 * h**3)
            measured = float(angular_derivative) * 2 * np.pi * integrate(profile * radius**2, radius)
        assert_allclose(k[0, 1, 2], np.sqrt(6) * measured, rtol=2e-13, atol=2e-13)

    def test_explicit_eos_and_interface_validation(self):
        radius = np.linspace(0, 1, 7)
        radial = radius[None, :]
        arguments = dict(
            radius=radius, pressure=1 - radius, gamma1=1.7,
            dgamma1_dlnrho=0.0, radial=radial, horizontal=radial / 2,
        )
        for name, value in (
            ("dgamma1_dlnrho", None),
            ("radius", np.array([0, 0.1, 0.2, 0.2, 0.5, 0.7, 1])),
            ("radius", radius[::-1]),
            ("gamma1", np.nan),
            ("gamma1", -1.0),
            ("pressure", -np.ones(7)),
            ("horizontal", np.ones((2, 7))),
            ("radial", radial.astype(complex)),
        ):
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    pressure_couplings(**dict(arguments, **{name: value}))
        without_derivative = dict(arguments)
        del without_derivative["dgamma1_dlnrho"]
        with self.assertRaises(TypeError):
            pressure_couplings(**without_derivative)

    def test_empty_modes_and_zero_pressure(self):
        radius = np.linspace(0, 1, 7)
        empty = np.empty((0, len(radius)))
        result = pressure_couplings(radius, radius * 0, 1.7, 0.0, empty, empty)
        self.assertEqual(result.shape, (0, 0, 0))
        radial = radius[None, :]
        result = pressure_couplings(radius, radius * 0, 1.7, 0.0, radial, radial / 2)
        assert_allclose(result, 0, atol=0)


if __name__ == "__main__":
    unittest.main()

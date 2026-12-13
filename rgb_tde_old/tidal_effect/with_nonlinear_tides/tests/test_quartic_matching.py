"""Fourth variations checked against exact material and Newtonian energies."""

from decimal import Decimal, localcontext
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides.quartic_matching import (
    quartic_pressure_density, quartic_gravity_pair_kernel,
    pressure_self_coupling, gravity_self_coupling, isotropic_quartic_tensor,
)


def determinant(matrix):
    return (matrix[0][0]*(matrix[1][1]*matrix[2][2]-matrix[1][2]*matrix[2][1])
            - matrix[0][1]*(matrix[1][0]*matrix[2][2]-matrix[1][2]*matrix[2][0])
            + matrix[0][2]*(matrix[1][0]*matrix[2][1]-matrix[1][1]*matrix[2][0]))


def integrate(values, radius):
    return np.sum((values[:-1]+values[1:])*np.diff(radius)/2)


class QuarticMatchingTests(unittest.TestCase):
    def test_pressure_density_from_exact_determinant_energy_with_variable_eos(self):
        # This mixture has nonzero first AND second adiabatic Gamma derivatives.
        # Exact U(J)=sum p_i/(gamma_i-1) J^(1-gamma_i) is differentiated,
        # rather than any formula for f'''' or the determinant invariants.
        matrix = np.array([[0.7, 0.3, -0.2], [-0.4, 0.2, 0.1], [0.15, -0.25, 0.4]])
        with localcontext() as context:
            context.prec = 90
            D = Decimal
            pressure_parts = (D("1.4"), D("0.6"))
            powers = (D(2), D(5)/3)
            pressure = sum(pressure_parts)
            gamma = sum(p*g for p, g in zip(pressure_parts, powers))/pressure
            moment2 = sum(p*g*g for p, g in zip(pressure_parts, powers))/pressure
            moment3 = sum(p*g*g*g for p, g in zip(pressure_parts, powers))/pressure
            first = moment2-gamma*gamma
            second = moment3-3*gamma*moment2+2*gamma**3
            self.assertNotEqual(second, 0)
            A = [[D(str(value)) for value in row] for row in matrix]
            h = D("1e-10")

            def energy(q):
                J = determinant([[D(i == j)+q*A[i][j] for j in range(3)] for i in range(3)])
                return sum(p/(g-1)*J**(1-g) for p, g in zip(pressure_parts, powers))

            fourth = (energy(2*h)-4*energy(h)+6*energy(0)-4*energy(-h)+energy(-2*h))/h**4
            expected = float(fourth/24)
        actual = quartic_pressure_density(matrix, float(pressure), float(gamma), float(first), float(second))
        assert_allclose(actual, expected, rtol=6e-14, atol=1e-15)
        incomplete = quartic_pressure_density(matrix, float(pressure), float(gamma), float(first), 0)
        self.assertGreater(abs(actual-incomplete), 1e-5)

    def test_gravity_kernel_from_exact_pair_energy_fourth_derivative(self):
        separation = np.array([1.1, -0.7, 0.4])
        displacement = np.array([-0.2, 0.3, 0.13])
        with localcontext() as context:
            context.prec = 90
            D = Decimal
            d = [D(str(v)) for v in separation]
            v = [D(str(v)) for v in displacement]
            h = D("1e-10")

            def potential(q):
                return 1/sum((a+q*b)**2 for a, b in zip(d, v)).sqrt()

            fourth = (potential(2*h)-4*potential(h)+6*potential(0)-4*potential(-h)+potential(-2*h))/h**4
        assert_allclose(quartic_gravity_pair_kernel(separation, displacement), float(fourth), rtol=3e-14)
        assert_allclose(quartic_gravity_pair_kernel(separation, 1.7*separation),
                        24*1.7**4/np.linalg.norm(separation), rtol=2e-14)
        self.assertEqual(quartic_gravity_pair_kernel(np.zeros(3), np.zeros(3)), 0)
        with self.assertRaises(ValueError):
            quartic_gravity_pair_kernel(np.zeros(3), np.ones(3))

    def test_discrete_homology_recovers_full_binding_energy(self):
        # Every pair scales by 1+q, so W(q)=W0/(1+q) for any mass cloud.
        rng = np.random.default_rng(309)
        positions = rng.normal(size=(11, 3))
        masses = rng.uniform(0.2, 1.0, size=11)
        difference = positions[:, None]-positions[None, :]
        distance = np.linalg.norm(difference, axis=-1)
        inverse = np.divide(1, distance, out=np.zeros_like(distance), where=distance > 0)
        mass_product = masses[:, None]*masses[None, :]
        binding = -np.sum(mass_product*inverse)/2
        fourth = -np.sum(mass_product*quartic_gravity_pair_kernel(difference, difference))/2
        assert_allclose(fourth, 24*binding, rtol=3e-15)

    def test_affine_pressure_match_and_canonical_fourth_derivative_factor(self):
        radius = np.linspace(0, 1, 67)**1.3
        pressure = 1-radius**2
        gamma = 1.5+0.2*radius
        actual = pressure_self_coupling(radius, pressure, gamma, 0.13, -0.2,
                                        2*radius, radius)
        # The affine field has tr(A)=0, tr(A²)=15/(2pi), independent of angle.
        expected = 675/(4*np.pi**2)*4*np.pi*integrate(pressure*gamma*radius**2, radius)
        assert_allclose(actual, expected, rtol=3e-14)
        for factor in (-1.8, 0.4):
            changed = pressure_self_coupling(radius, pressure, gamma, 0.13, -0.2,
                                             factor*2*radius, factor*radius)
            assert_allclose(changed, factor**4*actual, rtol=3e-14)

    def test_full_affine_gravity_matches_exact_deformed_sphere_and_converges(self):
        # For xi=grad(r²Y20), the exact affine ellipsoid energy has
        # K0000=45 W0/(14pi²). This holds for every spherical density.
        density = 0.7
        binding = -16*np.pi**2*density**2/15
        exact = 45*binding/(14*np.pi**2)
        errors = []
        for size in (33, 65, 129):
            radius = np.linspace(0, 1, size)
            value = gravity_self_coupling(radius, np.full(size, density), 2*radius, radius,
                                          angular_points=64)
            errors.append(abs(value-exact))
        self.assertLess(errors[-1]/abs(exact), 5e-4)
        self.assertLess(errors[1], errors[0]/2.8)
        self.assertLess(errors[2], errors[1]/2.8)
        self.assertLess(value, 0)

    def test_gravity_normalization_density_and_length_scalings(self):
        radius = np.linspace(0, 1, 35)
        density = (1-radius**2)**2
        radial, horizontal = 2*radius+0.1*radius**3, radius-0.12*radius**3
        original = gravity_self_coupling(radius, density, radial, horizontal, angular_points=32)
        scaled = gravity_self_coupling(radius, 1.7*density, -1.3*radial, -1.3*horizontal, angular_points=32)
        assert_allclose(scaled, 1.7**2*1.3**4*original, rtol=5e-13)
        length = 2.2
        changed = gravity_self_coupling(length*radius, density, length*radial, length*horizontal, angular_points=32)
        assert_allclose(changed, length**5*original, rtol=5e-13)

    def test_complete_single_multiplet_angular_tensor(self):
        rng = np.random.default_rng(9)
        K0000 = 3.2
        tensor = isotropic_quartic_tensor(K0000)
        for _ in range(5):
            direction = rng.normal(size=5)
            actual = np.einsum("abcd,a,b,c,d", tensor, direction, direction, direction, direction)
            assert_allclose(actual, K0000*np.dot(direction, direction)**2, rtol=2e-15)

    def test_eos_inputs_and_multi_radial_scope_are_explicit(self):
        for bad in (None, np.nan, 1j):
            with self.assertRaises(ValueError):
                quartic_pressure_density(np.eye(3), 1, 1.7, 0, bad)
        radius = np.linspace(0, 1, 9)
        radial = np.stack((radius, 2*radius))
        with self.assertRaisesRegex(ValueError, "one complete"):
            gravity_self_coupling(radius, 1-radius, radial, radial/2)
        with self.assertRaisesRegex(ValueError, "one complete"):
            pressure_self_coupling(radius, 1-radius, 1.7, 0, 0, radial, radial/2)

    def test_density_interface_allows_continuous_displacement_but_rejects_horizontal_jump(self):
        # A density jump is represented by two one-sided values at one radius.
        # The pair-energy Taylor expansion still needs the displacement to
        # agree there, so that relative displacement vanishes with separation.
        inner = np.linspace(0, 0.4, 17)
        outer = np.linspace(0.4, 1, 21)
        radius = np.concatenate((inner, outer))
        density = np.concatenate((np.ones(len(inner)), np.full(len(outer), 0.3)))
        radial, horizontal = 2*radius, radius.copy()
        value = gravity_self_coupling(radius, density, radial, horizontal, angular_points=24)
        self.assertTrue(np.isfinite(value))
        self.assertLess(value, 0)
        discontinuous = horizontal.copy()
        discontinuous[len(inner):] += 0.1
        with self.assertRaisesRegex(ValueError, "continuous displacement"):
            gravity_self_coupling(radius, density, radial, discontinuous, angular_points=24)


if __name__ == "__main__":
    unittest.main()

"""Regressions for input broadcasting and circular-branch edge cases.

Circular expectations come from an analytic quadratic in Omega**2, rather
than invoking the solver's residual or a second numerical root finder.
"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides import BinaryTideCalculator, Star


def synthetic_star(alpha, epsilon):
    """Two copies at separation one give F(x)=x²-1-eps[1+3/(1-alpha*x²)]."""
    radius = 0.1
    omega = 2*np.sqrt(2/alpha)
    # From the quadrupolar action for M1=M2=1, N=1, and R_orbit=1.
    overlap = np.sqrt(5*epsilon*omega**2/(24*np.pi*radius**2))
    return Star("synthetic-circular-regression", 1., radius,
                np.array([omega]), np.array([0]), np.ones(1),
                np.array([overlap]), 1., 1., np.array([0., 1.]),
                np.ones(2), np.array([[0., 1.]]), np.array([[0., 0.5]]))


def exact_lower_frequency_ratio(alpha, epsilon):
    """Positive low root of alpha*z²-[1+alpha*(1+eps)]*z+1+4*eps=0."""
    b = 1+alpha*(1+epsilon)
    discriminant = b*b-4*alpha*(1+4*epsilon)
    if discriminant < 0:
        raise ValueError("No real circular root")
    # Rationalized quadratic expression avoids cancellation in the low root.
    return np.sqrt(2*(1+4*epsilon)/(b+np.sqrt(discriminant)))


class InitializationRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.star = Star.load("MAMS0p15Msun", modes="all")
        cls.calculator = BinaryTideCalculator(cls.star, cls.star)

    def test_singleton_mode_data_cannot_broadcast_over_all_modes(self):
        for field in ("D", "N", "n_pg", "xi_r", "xi_h"):
            with self.subTest(field=field):
                malformed = replace(self.star, **{field: getattr(self.star, field)[:1]})
                with self.assertRaises(ValueError):
                    BinaryTideCalculator(malformed, self.star)

    def test_position_and_velocity_require_explicit_three_vectors(self):
        radius = 5*self.star.radius
        for position, velocity in ((radius, [0., 0.1, 0.]),
                                   ([radius, 0., 0.], [0.1]),
                                   ([radius, 0., 0.], 0.1)):
            with self.subTest(position=position, velocity=velocity):
                with self.assertRaises(ValueError):
                    self.calculator.initial_state(position, velocity)

    def test_zero_binding_normalizer_is_rejected_before_diagnostics(self):
        with self.assertRaises(ValueError):
            BinaryTideCalculator(replace(self.star, U=0.), self.star)

    def test_uncoupled_lowest_frequency_does_not_block_circular_solution(self):
        alpha, epsilon = .81, .002
        active = synthetic_star(alpha, epsilon)
        mixed = replace(active, omega=np.array([np.sqrt(2), active.omega[0]]),
                        n_pg=np.array([-1, 0]), N=np.ones(2),
                        D=np.array([0., active.D[0]]),
                        xi_r=np.vstack((active.xi_r, active.xi_r)),
                        xi_h=np.vstack((active.xi_h, active.xi_h)))
        calculator = BinaryTideCalculator(mixed, mixed)
        initial, omega = calculator.circular_initial_state(1.)
        expected = np.sqrt(2)*exact_lower_frequency_ratio(alpha, epsilon)
        self.assertAlmostEqual(omega, expected, delta=2e-12)
        _, _, coordinates, momenta = calculator.unpack(initial)
        assert_allclose(coordinates[[0, 2]], 0, atol=0)
        assert_allclose(momenta[[0, 2]], 0, atol=0)

        uncoupled = replace(mixed, D=np.zeros(2))
        free_calculator = BinaryTideCalculator(uncoupled, uncoupled)
        initial, omega = free_calculator.circular_initial_state(1.)
        self.assertAlmostEqual(omega, np.sqrt(2), delta=2e-14)
        assert_allclose(initial[6:], 0, atol=0)

    def test_two_interior_circular_roots_select_the_kepler_connected_root(self):
        alpha, epsilon = .81, .002
        # Both former bracket endpoints are negative despite two interior roots.
        residual = lambda x: x*x-1-epsilon*(1+3/(1-alpha*x*x))
        self.assertLess(residual(1.), 0)
        self.assertLess(residual(1.1), 0)
        self.assertGreater(residual(1.04), 0)
        star = synthetic_star(alpha, epsilon)
        initial, omega = BinaryTideCalculator(star, star).circular_initial_state(1.)
        self.assertTrue(np.all(np.isfinite(initial)))
        self.assertAlmostEqual(omega/np.sqrt(2),
                               exact_lower_frequency_ratio(alpha, epsilon), delta=2e-12)
        self.assertLess(omega/np.sqrt(2), 1.04)

    def test_near_pole_circular_root_is_not_excluded_by_fixed_frequency_margin(self):
        alpha, epsilon = 1/1.0005**2, 1e-9
        star = synthetic_star(alpha, epsilon)
        initial, omega = BinaryTideCalculator(star, star).circular_initial_state(1.)
        self.assertTrue(np.all(np.isfinite(initial)))
        ratio = omega/np.sqrt(2)
        self.assertAlmostEqual(ratio, exact_lower_frequency_ratio(alpha, epsilon), delta=3e-12)
        self.assertGreater(ratio, 1.)
        self.assertLess(ratio, 1.0005)

    def test_genuine_absence_of_circular_roots_is_rejected(self):
        alpha, epsilon = .81, .02
        with self.assertRaises(ValueError):
            exact_lower_frequency_ratio(alpha, epsilon)
        star = synthetic_star(alpha, epsilon)
        with self.assertRaises(ValueError):
            BinaryTideCalculator(star, star).circular_initial_state(1.)


if __name__ == "__main__":
    unittest.main()

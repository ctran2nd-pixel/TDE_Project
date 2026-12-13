"""Independent checks of the weakly nonlinear, conservative tidal system.

The nonzero coefficients below are synthetic TEST FIXTURES. They test the
Hamiltonian implementation and are not estimates for the bundled MESA stars.
All five angular components and radial cross-couplings are exercised.
"""

from dataclasses import replace
from itertools import permutations
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides import BASIS, BinarySystem, Star
from binary_tides.nonlinear import NonlinearCouplings, quadratic_quadrupole_from_star


def stf(matrix):
    """Independent Cartesian symmetric trace-free projection."""
    symmetric = (matrix + matrix.swapaxes(-1, -2)) / 2
    return symmetric - np.trace(symmetric, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3


def tensors(components):
    return np.einsum("...a,aij->...ij", components, BASIS)


def components(matrix):
    return np.einsum("...ij,aij->...a", matrix, BASIS)


def rotate_components(values, rotation):
    return components(rotation @ tensors(values) @ rotation.T)


def first_modes(star, count):
    """Retain actual mode profiles while making a small cross-mode fixture."""
    return replace(star, **{
        key: getattr(star, key)[:count].copy()
        for key in ("omega", "n_pg", "N", "D", "xi_r", "xi_h")
    })


def fixture_couplings(star, seed):
    count = len(star.omega)
    rng = np.random.default_rng(seed)
    raw = rng.normal(scale=120, size=(count, count, count))
    kappa = sum(raw.transpose(order) for order in permutations(range(3))) / 6
    raw_beta = rng.normal(scale=1.3, size=(count, count))
    beta = (raw_beta + raw_beta.T) / 2
    return NonlinearCouplings.from_star(
        star, kappa, beta,
        provenance="Synthetic unit-test fixture; not a stellar coefficient match",
    )


class NonlinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1 = first_modes(Star.load("MAMS0p15Msun"), 2)
        cls.s2 = Star.load("MAMS0p3Msun", modes="f")
        cls.coefficients = (fixture_couplings(cls.s1, 921), fixture_couplings(cls.s2, 742))
        cls.linear = BinarySystem(cls.s1, cls.s2)
        cls.system = BinarySystem(cls.s1, cls.s2, nonlinear=cls.coefficients)

    def generic_state(self):
        system = self.system
        state = system.initial_state([1.1, -0.7, 0.6], [0.04, 0.37, -0.08])
        rng = np.random.default_rng(6501)
        state[system.u_slice] = rng.normal(scale=0.002, size=system.n_coords)
        state[system.p_slice] = rng.normal(scale=0.011, size=system.n_coords)
        return state

    def independent_potential(self, position, u):
        """Direct matrix contractions, independent of production gradients."""
        system = self.system
        radius = np.linalg.norm(position)
        direction = position / radius
        value = -np.prod(system.mass) / radius
        value += 0.5 * np.sum(system.omega[:, None] ** 2 * u**2)
        for owner, coefficients in enumerate(self.coefficients):
            selected = system.owner == owner
            matrices = tensors(u[selected])
            field = system.mass[1-owner] * (np.eye(3) - 3*np.outer(direction, direction)) / radius**3
            quadrupole = np.einsum("n,nij->ij", system.c[selected], matrices)
            for n in range(len(matrices)):
                for m in range(len(matrices)):
                    quadrupole += coefficients.beta[n, m] * stf(matrices[n] @ matrices[m])
                    for k in range(len(matrices)):
                        value += coefficients.kappa[n, m, k] * np.trace(
                            matrices[n] @ matrices[m] @ matrices[k]
                        ) / 6
            value += 0.5*np.sum(quadrupole*field)
        return value

    def test_full_potential_matches_cartesian_definition(self):
        position, _, u, _ = self.system.unpack(self.generic_state())
        self.assertAlmostEqual(
            self.system.potential(position, u),
            self.independent_potential(position, u), delta=3e-16,
        )

    def test_orbital_and_modal_forces_are_potential_gradients(self):
        system = self.system
        position, _, u, _ = system.unpack(self.generic_state())
        h = 2e-6
        orbital_force = np.array([
            -(self.independent_potential(position+h*axis, u)
              - self.independent_potential(position-h*axis, u))/(2*h)
            for axis in np.eye(3)
        ])
        modal_force = np.zeros_like(u)
        for n in range(system.n_modes):
            for a in range(5):
                increment = np.zeros_like(u)
                increment[n, a] = h
                modal_force[n, a] = -(
                    self.independent_potential(position, u+increment)
                    - self.independent_potential(position, u-increment)
                )/(2*h)
        assert_allclose(system.mu*system.acceleration(position, u), orbital_force,
                        rtol=3e-9, atol=5e-12)
        assert_allclose(system.mode_acceleration(position, u), modal_force,
                        rtol=2e-8, atol=2e-10)
        self.assertGreater(np.linalg.norm(
            system.mode_acceleration(position, u)-self.linear.mode_acceleration(position, u)
        ), 1e-5)

    def test_mode_stiffness_is_the_force_jacobian(self):
        system = self.system
        position, _, u, _ = system.unpack(self.generic_state())
        hessian = system.mode_stiffness(position, u)
        numerical = np.zeros_like(hessian)
        h = 1e-6
        for index in range(system.n_coords):
            increment = np.zeros_like(u)
            increment.ravel()[index] = h
            numerical[:, index] = -(
                system.mode_acceleration(position, u+increment)
                - system.mode_acceleration(position, u-increment)
            ).ravel()/(2*h)
        assert_allclose(hessian, numerical, rtol=2e-9, atol=8e-11)
        assert_allclose(hessian, hessian.T, rtol=0, atol=3e-14)

    def test_matched_quadrupole_is_the_material_mass_integral(self):
        star = self.s1
        coefficients = NonlinearCouplings.from_star(star, np.zeros((2, 2, 2)))
        u = self.generic_state()[self.system.u_slice].reshape(self.system.n_modes, 5)[:2]
        # Gauss-Legendre times equispaced azimuth integrates these sphere
        # polynomials exactly. No beta reduction formula enters this reference.
        z, z_weights = np.polynomial.legendre.leggauss(7)
        phi = 2*np.pi*np.arange(16)/16
        directions = np.array([
            [np.sqrt(1-height**2)*np.cos(angle),
             np.sqrt(1-height**2)*np.sin(angle), height]
            for height in z for angle in phi
        ])
        weights = np.repeat(z_weights, len(phi))*2*np.pi/len(phi)
        matrices = tensors(u)
        matrix_n = np.einsum("nij,dj->ndi", matrices, directions)
        scalar = np.einsum("di,ndi->nd", directions, matrix_n)
        scale = np.where(star.D < 0, -1., 1.)/np.sqrt(star.mass*star.N)
        radial = scale[:, None]*star.xi_r
        horizontal = scale[:, None]*star.xi_h
        displacement = np.sqrt(15/(8*np.pi))*(
            np.einsum("nr,nd,di->rdi", radial-2*horizontal, scalar, directions)
            + 2*np.einsum("nr,ndi->rdi", horizontal, matrix_n)
        )
        angular_moment = np.einsum("d,rdi,rdj->rij", weights, displacement, displacement)
        physical_radius = star.radius*star.r
        integrand = star.rho[:, None, None]*physical_radius[:, None, None]**2*angular_moment
        trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        expected = stf(trapezoid(integrand, x=physical_radius, axis=0))
        assert_allclose(coefficients.quadrupole(u), expected, rtol=8e-14, atol=1e-19)

    def test_quadratic_matching_is_invariant_under_eigenfunction_rescaling(self):
        factors = np.array([-2.7, 0.31])
        star = replace(self.s1, N=self.s1.N*factors**2, D=self.s1.D*factors,
                       xi_r=self.s1.xi_r*factors[:, None],
                       xi_h=self.s1.xi_h*factors[:, None])
        assert_allclose(quadratic_quadrupole_from_star(star),
                        quadratic_quadrupole_from_star(self.s1), rtol=3e-15, atol=3e-16)

    def test_zero_coefficients_recover_linear_rhs_and_observables(self):
        zero = BinarySystem(self.s1, self.s2, nonlinear=(
            NonlinearCouplings.zeros(self.s1), NonlinearCouplings.zeros(self.s2),
        ))
        state = self.generic_state()
        assert_allclose(zero.rhs(0, state), self.linear.rhs(0, state), rtol=3e-15, atol=1e-17)
        _, _, u, _ = zero.unpack(state)
        assert_allclose(zero.quadrupoles(u), self.linear.quadrupoles(u), rtol=0, atol=0)
        actual = zero.diagnostics(np.array([0.]), state[:, None])
        expected = self.linear.diagnostics(np.array([0.]), state[:, None])
        for key in ("E_total", "E_modes", "E_interaction", "J_total", "quadrupoles"):
            assert_allclose(actual[key], expected[key], rtol=3e-15, atol=1e-17)

    def test_nonzero_couplings_include_quadratic_observable(self):
        system = self.system
        _, _, u, _ = system.unpack(self.generic_state())
        expected = self.linear.quadrupoles(u)
        for owner, coefficients in enumerate(self.coefficients):
            matrices = tensors(u[system.owner == owner])
            for n in range(len(matrices)):
                for m in range(len(matrices)):
                    expected[owner] += coefficients.beta[n, m] * stf(matrices[n] @ matrices[m])
        assert_allclose(system.quadrupoles(u), expected, rtol=3e-15, atol=1e-19)
        self.assertGreater(np.linalg.norm(expected-self.linear.quadrupoles(u)), 1e-6)

    def test_rotation_covariance_and_scalar_potential(self):
        system = self.system
        state = self.generic_state()
        position, velocity, u, p = system.unpack(state)
        # Proper rotation about a generic axis, so no coordinate plane is privileged.
        axis = np.array([2., -3., 5.])
        axis /= np.linalg.norm(axis)
        skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                         [-axis[1], axis[0], 0]])
        angle = 0.713
        rotation = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)
        transformed = state.copy()
        transformed[:3] = rotation@position
        transformed[3:6] = rotation@velocity
        transformed[system.u_slice] = rotate_components(u, rotation).ravel()
        transformed[system.p_slice] = rotate_components(p, rotation).ravel()
        expected = system.rhs(0, state).copy()
        expected[:3] = rotation@expected[:3]
        expected[3:6] = rotation@expected[3:6]
        expected[system.u_slice] = rotate_components(p, rotation).ravel()
        expected[system.p_slice] = rotate_components(
            expected[system.p_slice].reshape(system.n_modes, 5), rotation
        ).ravel()
        assert_allclose(system.rhs(0, transformed), expected, rtol=5e-14, atol=3e-16)
        self.assertAlmostEqual(system.potential(position, u), system.potential(
            rotation@position, rotate_components(u, rotation)), delta=3e-16)

    def test_instantaneous_energy_and_noether_momentum_balance(self):
        system = self.system
        state = self.generic_state()
        rate = system.rhs(0, state)
        position, velocity, u, p = system.unpack(state)
        h = 1e-5
        diagnostics = system.diagnostics(
            np.array([-h, h]), np.column_stack((state-h*rate, state+h*rate))
        )
        energy_rate = np.diff(diagnostics["E_total"])[0]/(2*h)
        momentum_rate = np.diff(diagnostics["J_total"], axis=0)[0]/(2*h)
        self.assertLess(abs(energy_rate), 4e-9)
        assert_allclose(momentum_rate, 0, atol=5e-11)
        # Compare the diagnostic to an independently assembled Hamiltonian too.
        kinetic = 0.5*system.mu*np.dot(velocity, velocity) + 0.5*np.sum(p*p)
        energy = system.diagnostics(np.array([0.]), state[:, None])["E_total"][0]
        self.assertAlmostEqual(energy, kinetic+self.independent_potential(position, u), delta=3e-16)
        self.assertGreater(abs(np.diff(diagnostics["E_orb"])[0]/(2*h)), 1e-7)

    def test_static_response_has_the_derived_second_order_coefficient(self):
        system = self.system
        base_position = np.array([0.45, -0.34, 0.29])
        base_field = system.tidal_components(base_position)
        u1 = -0.5*system.c[:, None]*base_field[system.owner]/system.omega[:, None]**2
        u2 = np.zeros_like(u1)
        quadratic_observable = np.zeros((2, 3, 3))
        # Construct perturbation theory explicitly in Cartesian tensors. This
        # independently checks every 1/2 in the static response and observable.
        for owner, coefficients in enumerate(self.coefficients):
            selected = system.owner == owner
            matrices = tensors(u1[selected])
            field = tensors(base_field[owner])
            gradient = np.zeros_like(matrices)
            for n in range(len(matrices)):
                for m in range(len(matrices)):
                    gradient[n] += coefficients.beta[n, m]*stf(field@matrices[m])
                    quadratic_observable[owner] += coefficients.beta[n, m]*stf(matrices[n]@matrices[m])
                    for k in range(len(matrices)):
                        gradient[n] += 0.5*coefficients.kappa[n, m, k]*stf(matrices[m]@matrices[k])
            u2[selected] = -components(gradient)/system.omega[selected, None]**2
        q1 = self.linear.quadrupoles(u1)
        q2 = self.linear.quadrupoles(u2)+quadratic_observable
        self.assertGreater(np.linalg.norm(q2), 1e-8)
        remainders = []
        corrections = []
        for strength in (0.125, 0.0625, 0.03125):
            position = base_position/strength**(1/3)
            answer = root(
                lambda flat: system.mode_acceleration(position, flat.reshape(system.n_modes, 5)).ravel(),
                (strength*u1+strength**2*u2).ravel(), tol=1e-11,
            )
            residual = system.mode_acceleration(position, answer.x.reshape(system.n_modes, 5))
            self.assertLess(np.max(np.abs(residual)), 2e-12)
            quadrupole = system.quadrupoles(answer.x.reshape(system.n_modes, 5))
            corrections.append(np.linalg.norm(quadrupole-strength*q1))
            remainders.append(np.linalg.norm(quadrupole-strength*q1-strength**2*q2))
        # Nonlinear response is quadratic; the first omitted response is cubic.
        assert_allclose(np.array(corrections[:-1])/corrections[1:], 4, rtol=0.015)
        assert_allclose(np.array(remainders[:-1])/remainders[1:], 8, rtol=0.02)

    def test_adiabatic_initialization_solves_the_nonlinear_equilibrium(self):
        system = self.system
        position = np.array([0.8, -0.5, 0.4])
        velocity = np.array([0.04, 0.37, -0.08])
        state = system.initial_state(position, velocity, mode_initialization="adiabatic")
        _, _, u, p = system.unpack(state)
        assert_allclose(system.mode_acceleration(position, u), 0, atol=2e-14)
        self.assertGreater(np.linalg.eigvalsh(system.mode_stiffness(position, u))[0], 0)
        linear_state = self.linear.initial_state(position, velocity, mode_initialization="adiabatic")
        self.assertGreater(np.linalg.norm(u-self.linear.unpack(linear_state)[2]), 1e-10)
        h = 1e-4
        plus = system.initial_state(position+h*velocity, velocity, mode_initialization="adiabatic")
        minus = system.initial_state(position-h*velocity, velocity, mode_initialization="adiabatic")
        expected_p = (system.unpack(plus)[2]-system.unpack(minus)[2])/(2*h)
        assert_allclose(p, expected_p, rtol=5e-8, atol=5e-13)

    def test_nonlinear_circular_initialization_gives_a_periodic_rotating_pattern(self):
        system = self.system
        separation = 2.5*system.contact_radius
        state, frequency = system.circular_initial_state(separation)
        position, _, u, p = system.unpack(state)
        assert_allclose(system.acceleration(position, u),
                        [-frequency**2*separation, 0, 0], atol=3e-13)
        generator = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 0.]])
        matrices = tensors(u)
        commutator = generator@matrices-matrices@generator
        assert_allclose(p, frequency*components(commutator), atol=3e-16)
        expected_acceleration = frequency**2*components(generator@commutator-commutator@generator)
        assert_allclose(system.mode_acceleration(position, u), expected_acceleration, atol=3e-13)
        result = system.run(state, 2*np.pi/frequency, samples=41, rtol=1e-10, atol=1e-12)
        assert_allclose(result.y[:, -1], state, rtol=0, atol=3e-9)
        assert_allclose(result.diagnostics["separation"], separation, rtol=0, atol=3e-9)
        for index, time in enumerate(result.t):
            angle = frequency*time
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                                 [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            evolved = result.y[system.u_slice, index].reshape(system.n_modes, 5)
            assert_allclose(evolved, rotate_components(u, rotation), rtol=0, atol=4e-10)

    def test_integrated_conservation_converges_with_tolerance(self):
        system = self.system
        a, eccentricity = 1.5, 0.2
        state = system.eccentric_initial_state(a, eccentricity, mode_initialization="zero")
        rng = np.random.default_rng(18)
        state[system.u_slice] = rng.normal(scale=1e-4, size=system.n_coords)
        state[system.p_slice] = rng.normal(scale=5e-4, size=system.n_coords)
        period = 2*np.pi*np.sqrt(a**3/system.total_mass)
        errors = []
        for tolerance in (1e-6, 1e-10):
            result = system.run(state, 2*period, samples=161,
                                rtol=tolerance, atol=tolerance/100)
            self.assertEqual(result.metadata["termination"], "time_limit")
            energy = result.diagnostics["E_total"]
            momentum = result.diagnostics["J_total"]
            energy_scale = np.prod(system.mass)/a
            errors.append(np.max(np.abs(energy-energy[0]))/energy_scale)
            if tolerance == 1e-10:
                self.assertLess(errors[-1], 3e-9)
                self.assertLess(np.max(np.linalg.norm(momentum-momentum[0], axis=1))
                                / np.linalg.norm(momentum[0]), 3e-9)
        self.assertLess(errors[1], errors[0]/30)

    def test_time_reversal_of_nonlinear_trajectory(self):
        system = self.system
        state = self.generic_state()

        def reverse(value):
            reversed_state = value.copy()
            reversed_state[3:6] *= -1
            reversed_state[system.p_slice] *= -1
            return reversed_state

        forward = solve_ivp(system.rhs, (0, 1.7), state, method="DOP853", rtol=1e-11, atol=1e-13)
        self.assertTrue(forward.success)
        backward = solve_ivp(system.rhs, (0, 1.7), reverse(forward.y[:, -1]),
                             method="DOP853", rtol=1e-11, atol=1e-13)
        self.assertTrue(backward.success)
        assert_allclose(reverse(backward.y[:, -1]), state, rtol=0, atol=3e-10)

    def test_archive_roundtrip_checks_mode_identity(self):
        coefficients = self.coefficients[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"test_coefficients.npz"
            coefficients.save(path)
            restored = NonlinearCouplings.load(path, self.s1)
            assert_allclose(restored.kappa, coefficients.kappa, atol=0, rtol=0)
            assert_allclose(restored.beta, coefficients.beta, atol=0, rtol=0)
            changed = replace(self.s1, omega=self.s1.omega*1.001)
            with self.assertRaises(ValueError):
                NonlinearCouplings.load(path, changed)

    def test_invalid_coefficient_shapes_and_symmetries_are_rejected(self):
        count = len(self.s1.omega)
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.s1, np.zeros((count, count)))
        asymmetry = np.zeros((count, count, count))
        asymmetry[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.s1, asymmetry)
        invalid = np.zeros((count, count, count))
        invalid[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.s1, invalid)
        beta = np.zeros((count, count))
        beta[0, 1] = 1
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.s1, np.zeros((count, count, count)), beta)
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.s1, np.zeros((count, count, count), dtype=complex))

    def test_zero_mode_stars_preserve_the_point_mass_limit(self):
        stars = (Star.load("MAMS0p15Msun", modes="none"),
                 Star.load("MAMS0p3Msun", modes="none"))
        nonlinear = BinarySystem(*stars, nonlinear=tuple(NonlinearCouplings.zeros(s) for s in stars))
        linear = BinarySystem(*stars)
        state = linear.initial_state([1.1, -0.7, 0.6], [0.04, 0.37, -0.08])
        assert_allclose(nonlinear.rhs(0, state), linear.rhs(0, state), rtol=0, atol=0)
        self.assertEqual(nonlinear.mode_stiffness(state[:3], np.empty((0, 5))).shape, (0, 0))


if __name__ == "__main__":
    unittest.main()

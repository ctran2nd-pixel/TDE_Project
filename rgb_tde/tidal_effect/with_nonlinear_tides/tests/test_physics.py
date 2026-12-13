"""Physical regression checks for the orbit-mode Hamiltonian.

Run with ``python -m unittest discover -s tests -v`` from the project root.
The tests use the bundled stellar models and finish without running the demos.
"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides import BASIS, BinaryTideCalculator, Star


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1 = Star.load("MAMS0p3Msun", modes="f")
        cls.s2 = Star.load("MAMS0p5Msun", modes="f")
        cls.calc = BinaryTideCalculator(cls.s1, cls.s2)
        cls.point = BinaryTideCalculator(
            Star.load("MAMS0p3Msun", modes="none"),
            Star.load("MAMS0p5Msun", modes="none"),
        )

    def generic_state(self):
        """Unequal masses and all tensor components avoid planar cancellations."""
        c = self.calc
        y = c.initial_state([1.7, -1.2, 0.8], [0.08, 0.29, -0.13])
        rng = np.random.default_rng(2031)
        y[6:6+c.n_coords] = rng.normal(scale=0.004, size=c.n_coords)
        y[6+c.n_coords:] = rng.normal(scale=0.013, size=c.n_coords)
        return y

    def test_stf_basis_normalization_and_completeness(self):
        assert_allclose(BASIS, BASIS.transpose(0, 2, 1), atol=0)
        assert_allclose(np.trace(BASIS, axis1=1, axis2=2), 0, atol=1e-15)
        assert_allclose(np.einsum("aij,bij->ab", BASIS, BASIS), np.eye(5), atol=5e-16)
        rng = np.random.default_rng(29)
        matrix = rng.normal(size=(3, 3))
        expected = 0.5*(matrix+matrix.T)-np.eye(3)*np.trace(matrix)/3
        projected = np.einsum("aij,akl,kl->ij", BASIS, BASIS, matrix)
        assert_allclose(projected, expected, rtol=2e-15, atol=5e-16)

    def test_tidal_field_is_external_potential_hessian(self):
        c = self.calc
        R = np.array([1.7, -1.2, 0.8])
        h = 2e-5
        # Differentiate grad(-M/r)=M R/r^3 in Cartesian coordinates.
        hessian = np.empty((2, 3, 3))
        for j in range(3):
            dR = h*np.eye(3)[j]
            for a, companion_mass in enumerate(c.mass[::-1]):
                plus = companion_mass*(R+dR)/np.linalg.norm(R+dR)**3
                minus = companion_mass*(R-dR)/np.linalg.norm(R-dR)**3
                hessian[a, :, j] = (plus-minus)/(2*h)
        reconstructed = np.einsum("Aa,aij->Aij", c.tidal_components(R), BASIS)
        assert_allclose(reconstructed, hessian, rtol=2e-9, atol=2e-12)

    def test_orbital_force_is_hamiltonian_gradient(self):
        c = self.calc
        R, _, u, _ = c.unpack(self.generic_state())
        Q = c.quadrupoles(u)

        def potential(position):
            radius = np.linalg.norm(position)
            n = position/radius
            field = c.mass[::-1, None, None]*(np.eye(3)-3*np.outer(n, n))/radius**3
            return -np.prod(c.mass)/radius+0.5*np.sum(Q*field)

        h = 2e-5
        force = np.array([-(potential(R+h*e)-potential(R-h*e))/(2*h)
                          for e in np.eye(3)])
        assert_allclose(c.mu*c.acceleration(R, u), force, rtol=3e-9, atol=2e-12)

    def test_instantaneous_energy_and_angular_momentum_balance(self):
        c = self.calc
        y = self.generic_state()
        dy = c.rhs(0, y)
        h = 1e-5
        # Directional derivative probes the full Hamiltonian without integrating.
        d = c.diagnostics(np.array([-h, h]), np.column_stack((y-h*dy, y+h*dy)))
        energy_rate = np.diff(d["E_total"])[0]/(2*h)
        momentum_rate = np.diff(d["J_total"], axis=0)[0]/(2*h)
        self.assertLess(abs(energy_rate), 2e-10)
        assert_allclose(momentum_rate, np.zeros(3), atol=2e-11)
        # Nonzero exchange rules out a test using decoupled initial data.
        self.assertGreater(abs(np.diff(d["E_orb"])[0]/(2*h)), 1e-7)
        self.assertGreater(np.linalg.norm(np.diff(d["J_orb"], axis=0)[0]/(2*h)), 1e-7)

    def test_zero_tides_return_to_kepler_ellipse(self):
        c = self.point
        a = 3*c.contact_radius
        eccentricity = 0.35
        y0 = c.eccentric_initial_state(a, eccentricity)
        period = 2*np.pi*np.sqrt(a**3/c.total_mass)
        result = c.run(y0, period, samples=65, rtol=2e-12, atol=2e-14)
        self.assertEqual(result.metadata["termination"], "time_limit")
        assert_allclose(result.y[:, -1], y0, rtol=0, atol=2e-9)
        assert_allclose(result.diagnostics["eccentricity"], eccentricity, atol=2e-10)
        self.assertLess(result.metadata["max_abs_energy_error"], 2e-11)

    def test_exact_circular_solution_rotates_periodically(self):
        c = self.calc
        separation = 2.5*c.contact_radius
        y0, angular_frequency = c.circular_initial_state(separation)
        R, _, u, p = c.unpack(y0)
        assert_allclose(c.acceleration(R, u), [-angular_frequency**2*separation, 0, 0], atol=2e-13)
        # The m=0 coefficient is stationary and the m=2 pair rotates at 2 Omega.
        assert_allclose(p[:, 2], 2*angular_frequency*u[:, 1], atol=0)
        self.assertGreater(angular_frequency, np.sqrt(c.total_mass/separation**3))
        period = 2*np.pi/angular_frequency
        result = c.run(y0, period, samples=49, rtol=2e-11, atol=2e-13)
        assert_allclose(result.diagnostics["separation"], separation, rtol=0, atol=2e-9)
        assert_allclose(result.y[:, -1], y0, rtol=0, atol=3e-9)
        phase = angular_frequency*result.t
        evolved_u = result.y[6:6+c.n_coords].T.reshape(-1, c.n_modes, 5)
        assert_allclose(evolved_u[:, :, 1], np.cos(2*phase)[:, None]*u[None, :, 1], atol=3e-10)
        assert_allclose(evolved_u[:, :, 2], np.sin(2*phase)[:, None]*u[None, :, 1], atol=3e-10)

    def test_wide_circular_orbit_accepts_endpoint_root(self):
        c = self.calc
        separation = 1e4*c.contact_radius
        y0, angular_frequency = c.circular_initial_state(separation)
        self.assertTrue(np.all(np.isfinite(y0)))
        kepler = np.sqrt(c.total_mass/separation**3)
        self.assertAlmostEqual(angular_frequency/kepler, 1, delta=2e-13)
        R, _, u, _ = c.unpack(y0)
        residual = angular_frequency**2+c.acceleration(R, u)[0]/separation
        self.assertLess(abs(residual)/kepler**2, 2e-13)

    def test_encounter_initial_data_and_outbound_event(self):
        c = self.point
        pericenter = 2*c.contact_radius
        start_radius = 8*c.contact_radius
        v_infinity = 0.25*np.sqrt(c.total_mass/c.contact_radius)
        y0 = c.encounter_initial_state(pericenter, v_infinity, start_radius)
        d0 = c.diagnostics(np.array([0.]), y0[:, None])
        self.assertLess(d0["radial_velocity"][0], 0)
        self.assertAlmostEqual(d0["E_orb"][0], 0.5*c.mu*v_infinity**2, delta=2e-16)
        h_expected = np.sqrt(pericenter**2*v_infinity**2+2*c.total_mass*pericenter)
        self.assertAlmostEqual(np.linalg.norm(d0["J_orb"][0])/c.mu, h_expected, delta=5e-15)
        # Kepler's hyperbolic anomaly gives the round-trip time independently.
        a_abs = c.total_mass/v_infinity**2
        eccentricity = 1+pericenter/a_abs
        anomaly = np.arccosh((start_radius/a_abs+1)/eccentricity)
        flight_time = 2*np.sqrt(a_abs**3/c.total_mass)*(eccentricity*np.sinh(anomaly)-anomaly)
        result = c.run(y0, 1.2*flight_time, samples=51, rtol=2e-12, atol=2e-14,
                       outbound_radius=start_radius)
        self.assertEqual(result.metadata["termination"], "outbound_radius")
        self.assertGreater(result.t[-1], 0)
        self.assertAlmostEqual(result.t[-1]/flight_time, 1, delta=2e-10)
        self.assertAlmostEqual(result.diagnostics["separation"][-1], start_radius, delta=2e-11)
        self.assertGreater(result.diagnostics["radial_velocity"][-1], 0)

    def test_eigenfunction_sign_change_leaves_physics_invariant(self):
        altered = replace(self.s1, D=-self.s1.D, xi_r=-self.s1.xi_r, xi_h=-self.s1.xi_h)
        changed = BinaryTideCalculator(altered, self.s2)
        y = self.generic_state()
        assert_allclose(changed.rhs(0, y), self.calc.rhs(0, y), atol=0, rtol=0)
        d1 = self.calc.diagnostics(np.array([0.]), y[:, None])
        d2 = changed.diagnostics(np.array([0.]), y[:, None])
        for key in ("E_total", "J_total", "quadrupoles", "surface_displacement_sampled"):
            assert_allclose(d1[key], d2[key], atol=0, rtol=0)

    def test_zero_overlap_retains_an_unforced_free_mode(self):
        free_star = replace(self.s1, D=np.zeros_like(self.s1.D))
        c = BinaryTideCalculator(free_star, self.point.stars[1])
        y0 = c.initial_state([3*c.contact_radius, 0, 0],
                             [0, np.sqrt(c.total_mass/(3*c.contact_radius)), 0])
        rng = np.random.default_rng(318)
        y0[6:6+c.n_coords] = rng.normal(scale=1e-5, size=c.n_coords)
        y0[6+c.n_coords:] = rng.normal(scale=1e-5, size=c.n_coords)
        _, _, u0, p0 = c.unpack(y0)
        duration = 1.23*2*np.pi/c.omega[0]
        result = c.run(y0, duration, samples=31, rtol=2e-12, atol=2e-14)
        _, _, u1, p1 = c.unpack(result.y[:, -1])
        wt = c.omega[:, None]*duration
        expected_u = u0*np.cos(wt)+p0*np.sin(wt)/c.omega[:, None]
        expected_p = p0*np.cos(wt)-c.omega[:, None]*u0*np.sin(wt)
        assert_allclose(u1, expected_u, atol=1e-12)
        assert_allclose(p1, expected_p, atol=1e-12)
        assert_allclose(result.diagnostics["quadrupoles"], 0, atol=0)
        self.assertGreater(result.diagnostics["surface_displacement_sampled"][:, 0].max(), 0)
        self.assertTrue(np.all(np.isfinite(result.diagnostics["surface_displacement_sampled"])))

    def test_contact_event_matches_radial_kepler_fall(self):
        c = self.point
        initial_radius = 3*c.contact_radius
        y0 = c.initial_state([initial_radius, 0, 0],
                            [-np.sqrt(2*c.total_mass/initial_radius), 0, 0])
        contact_time = (2/3)*(initial_radius**1.5-c.contact_radius**1.5)/np.sqrt(2*c.total_mass)
        result = c.run(y0, 1.2*contact_time, samples=29, rtol=2e-12, atol=2e-14)
        self.assertEqual(result.metadata["termination"], "contact")
        self.assertAlmostEqual(result.t[-1]/contact_time, 1, delta=1e-10)
        self.assertAlmostEqual(result.diagnostics["separation"][-1], c.contact_radius, delta=1e-12)
        self.assertTrue(np.all(result.diagnostics["separation"] >= c.contact_radius-1e-12))

    def test_adiabatic_mode_velocity_follows_moving_equilibrium(self):
        c = self.calc
        R, V = np.array([1.7, -1.2, 0.8]), np.array([0.08, 0.29, -0.13])
        y = c.initial_state(R, V, mode_initialization="adiabatic")
        _, _, u, p = c.unpack(y)
        assert_allclose(c.omega[:, None]**2*u+0.5*c.c[:, None]*c.tidal_components(R)[c.owner], 0, atol=2e-18)
        h = 1e-4
        plus = c.initial_state(R+h*V, V, mode_initialization="adiabatic")
        minus = c.initial_state(R-h*V, V, mode_initialization="adiabatic")
        finite_difference = (c.unpack(plus)[2]-c.unpack(minus)[2])/(2*h)
        assert_allclose(p, finite_difference, rtol=5e-9, atol=5e-14)


if __name__ == "__main__":
    unittest.main()

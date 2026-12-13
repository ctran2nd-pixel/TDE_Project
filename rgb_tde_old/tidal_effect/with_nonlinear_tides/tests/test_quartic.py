"""Independent Hamiltonian checks of the quartic extension.

The coefficients in these tests are synthetic and are not stellar matches.
The two-multiplet fixture retains three distinct mixed radial invariants.
"""

from dataclasses import replace
from itertools import permutations
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides import BASIS, BinarySystem, Star
from binary_tides.nonlinear import NonlinearCouplings, CONVENTION


def first_modes(star, count):
    return replace(star, **{
        name: getattr(star, name)[:count].copy()
        for name in ("omega", "n_pg", "N", "D", "xi_r", "xi_h")
    })


def symmetric_derivative_tensor(raw):
    """Differentiate a homogeneous quartic polynomial by summing 24 orders."""
    return sum(raw.transpose(order) for order in permutations(range(4)))


def isotropic_quartic(dimension, strength):
    """Return the fourth derivative of strength * (x.x)^2."""
    eye = np.eye(dimension)
    return symmetric_derivative_tensor(strength * np.einsum("ij,kl->ijkl", eye, eye))


def mixed_quartic(strengths):
    """Fourth derivative from independent Cartesian trace definitions."""
    p0 = np.diag([1.0] * 5 + [0.0] * 5)
    p1 = np.eye(10) - p0
    mixed = np.block([[np.zeros((5, 5)), np.eye(5) / 2],
                      [np.eye(5) / 2, np.zeros((5, 5))]])
    raw = strengths[0] * np.einsum("ij,kl->ijkl", p0, p0)
    raw += strengths[1] * np.einsum("ij,kl->ijkl", p1, p1)
    raw += strengths[2] * np.einsum("ij,kl->ijkl", p0, p1)
    raw += strengths[3] * np.einsum("ij,kl->ijkl", mixed, mixed)
    matrices = np.concatenate((BASIS, BASIS))
    trace = np.einsum("aij,bjk,ckl,dli->abcd", matrices, matrices, matrices, matrices)
    trace[5:, :, :, :] = 0
    trace[:, 5:, :, :] = 0
    trace[:, :, :5, :] = 0
    trace[:, :, :, :5] = 0
    raw += strengths[4] * trace
    return symmetric_derivative_tensor(raw)


def rotate(u, matrix):
    tensors = np.einsum("na,aij->nij", u, BASIS)
    return np.einsum("nij,aij->na", matrix @ tensors @ matrix.T, BASIS)


class QuarticHamiltonianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.star = first_modes(Star.load("MAMS0p15Msun"), 2)
        cls.companion = Star.load("MAMS0p3Msun", modes="none")
        cls.strengths = np.array([1.4, 0.9, 0.5, -0.15, 0.24]) * 2e4
        raw = np.arange(8).reshape(2, 2, 2) - 2
        cls.kappa = sum(raw.transpose(p) for p in permutations(range(3))) * 9
        cls.couplings = NonlinearCouplings.from_star(
            cls.star, cls.kappa, quartic=mixed_quartic(cls.strengths),
            provenance="Synthetic quartic invariant fixture for verification only",
        )
        cls.system = BinarySystem(cls.star, cls.companion, nonlinear=(
            cls.couplings, NonlinearCouplings.zeros(cls.companion),
        ))

    def state(self):
        system = self.system
        state = system.initial_state([1.1, -0.7, 0.6], [0.04, 0.37, -0.08])
        rng = np.random.default_rng(24401)
        state[system.u_slice] = rng.normal(scale=0.002, size=system.n_coords)
        state[system.p_slice] = rng.normal(scale=0.003, size=system.n_coords)
        return state

    def direct_quartic(self, u):
        a, b = np.einsum("na,aij->nij", u, BASIS)
        g = self.strengths
        return (g[0] * np.trace(a @ a)**2 + g[1] * np.trace(b @ b)**2
                + g[2] * np.trace(a @ a) * np.trace(b @ b)
                + g[3] * np.trace(a @ b)**2 + g[4] * np.trace(a @ a @ b @ b))

    def direct_potential(self, position, u):
        system = self.system
        radius = np.linalg.norm(position)
        direction = position / radius
        matrices = np.einsum("na,aij->nij", u, BASIS)
        field = self.companion.mass * (np.eye(3) - 3*np.outer(direction, direction)) / radius**3
        q = np.einsum("n,nij->ij", self.star.coupling, matrices)
        cubic = 0.0
        for a in range(2):
            for b in range(2):
                q += self.couplings.beta[a, b] * (
                    (matrices[a] @ matrices[b] + matrices[b] @ matrices[a]) / 2
                    - np.eye(3)*np.trace(matrices[a] @ matrices[b])/3)
                for c in range(2):
                    cubic += self.kappa[a, b, c]*np.trace(matrices[a] @ matrices[b] @ matrices[c])/6
        return (-np.prod(system.mass)/radius + np.sum(system.omega[:, None]**2*u*u)/2
                + cubic + self.direct_quartic(u) + np.sum(field*q)/2)

    def test_dense_tensor_retains_all_three_mixed_radial_invariants(self):
        rng = np.random.default_rng(713)
        for _ in range(7):
            u = rng.normal(size=(2, 5))
            assert_allclose(self.couplings.quartic_energy(u), self.direct_quartic(u), rtol=3e-15)
        q = np.einsum("a,aij->ij", rng.normal(size=5), BASIS)
        assert_allclose(np.trace(q @ q @ q @ q), np.trace(q @ q)**2/2, rtol=3e-15)

    def test_quartic_force_and_hessian_match_cartesian_energy_differences(self):
        _, _, u, _ = self.system.unpack(self.state())
        step = 2e-6
        derivative = np.zeros_like(u)
        hessian = np.empty((u.size, u.size))
        for index in range(u.size):
            delta = np.zeros_like(u)
            delta.ravel()[index] = step
            derivative.ravel()[index] = (self.direct_quartic(u+delta)-self.direct_quartic(u-delta))/(2*step)
            hessian[:, index] = (
                self.couplings.quartic_gradient(u+delta)-self.couplings.quartic_gradient(u-delta)
            ).ravel()/(2*step)
        assert_allclose(self.couplings.quartic_gradient(u), derivative, rtol=3e-6, atol=3e-10)
        assert_allclose(self.couplings.quartic_hessian(u), hessian, rtol=3e-6, atol=3e-8)
        assert_allclose(np.sum(u*self.couplings.quartic_gradient(u)), 4*self.direct_quartic(u), rtol=3e-15)

    def test_full_potential_and_orbital_modal_forces_are_common_hamiltonian(self):
        system = self.system
        position, _, u, _ = system.unpack(self.state())
        assert_allclose(system.potential(position, u), self.direct_potential(position, u), rtol=3e-15)
        step = 2e-6
        expected_modal = np.zeros_like(u)
        for index in range(u.size):
            delta = np.zeros_like(u)
            delta.ravel()[index] = step
            expected_modal.ravel()[index] = -(
                self.direct_potential(position, u+delta)-self.direct_potential(position, u-delta)
            )/(2*step)
        expected_orbital = np.array([
            -(self.direct_potential(position+step*axis, u)-self.direct_potential(position-step*axis, u))/(2*step)
            for axis in np.eye(3)
        ])
        assert_allclose(system.mode_acceleration(position, u), expected_modal, rtol=3e-6, atol=4e-10)
        assert_allclose(system.mu*system.acceleration(position, u), expected_orbital, rtol=3e-9, atol=5e-12)

    def test_stiffness_includes_quartic_hessian_and_static_initialization(self):
        system = self.system
        position, velocity, u, _ = system.unpack(self.state())
        numerical = np.empty((u.size, u.size))
        step = 1e-6
        for index in range(u.size):
            delta = np.zeros_like(u)
            delta.ravel()[index] = step
            numerical[:, index] = -(
                system.mode_acceleration(position, u+delta)-system.mode_acceleration(position, u-delta)
            ).ravel()/(2*step)
        assert_allclose(system.mode_stiffness(position, u), numerical, rtol=2e-6, atol=5e-8)
        initial = system.initial_state(position, velocity, mode_initialization="adiabatic")
        assert_allclose(system.mode_acceleration(position, system.unpack(initial)[2]), 0, atol=2e-13)

    def test_rotation_covariance_and_internal_torque(self):
        system = self.system
        position, velocity, u, p = system.unpack(self.state())
        axis = np.array([1., 2., -3.])/np.sqrt(14)
        skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
        angle = 0.62
        rotation = np.eye(3)+np.sin(angle)*skew+(1-np.cos(angle))*(skew@skew)
        assert_allclose(self.couplings.quartic_gradient(rotate(u, rotation)),
                        rotate(self.couplings.quartic_gradient(u), rotation), rtol=8e-14, atol=2e-15)
        assert_allclose(system.mode_acceleration(rotation@position, rotate(u, rotation)),
                        rotate(system.mode_acceleration(position, u), rotation), rtol=8e-14, atol=2e-15)
        matrices = np.einsum("na,aij->nij", u, BASIS)
        infinitesimal = np.einsum("nij,aij->na", skew@matrices-matrices@skew, BASIS)
        assert_allclose(np.sum(self.couplings.quartic_gradient(u)*infinitesimal), 0, atol=2e-17)

    def test_quartic_trajectory_conserves_hamiltonian_and_angular_momentum(self):
        system = self.system
        state = self.state()
        result = solve_ivp(system.rhs, (0, 0.8), state, method="DOP853", rtol=2e-11, atol=2e-13,
                           t_eval=np.linspace(0, 0.8, 33))
        self.assertTrue(result.success)
        diagnostics = system.diagnostics(result.t, result.y)
        energy = diagnostics["E_total"]
        angular = diagnostics["J_total"]
        self.assertLess(np.max(np.abs(energy-energy[0])), 3e-11)
        self.assertLess(np.max(np.linalg.norm(angular-angular[0], axis=1)), 3e-11)
        position, velocity, u, p = system.unpack(state)
        expected = system.mu*np.dot(velocity, velocity)/2+np.sum(p*p)/2+self.direct_potential(position, u)
        assert_allclose(energy[0], expected, rtol=3e-15)

    def test_v2_archive_roundtrip_and_original_v1_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"quartic.npz"
            self.couplings.save(path)
            restored = NonlinearCouplings.load(path, self.star)
            assert_allclose(restored.quartic, self.couplings.quartic, rtol=0, atol=0)
            legacy = Path(directory)/"legacy.npz"
            np.savez(legacy, archive_version=np.array(1, dtype=np.int64), convention=np.asarray(CONVENTION),
                     fingerprint=np.asarray(self.couplings.fingerprint), provenance=np.asarray("Legacy fixture"),
                     kappa=self.couplings.kappa, beta=self.couplings.beta)
            old = NonlinearCouplings.load(legacy, self.star)
            u = self.system.unpack(self.state())[2]
            self.assertEqual(old.quartic_energy(u), 0)
            assert_allclose(old.intrinsic_energy(u), self.couplings.cubic_energy(u), rtol=0, atol=0)

    def test_capture_phase_bound_includes_quartic_internal_energy(self):
        from examples.tidal_capture import _record_capture_diagnostics
        system = self.system
        state = self.state()
        diagnostics = system.diagnostics(np.array([0.]), state[:, None])
        result = SimpleNamespace(diagnostics=diagnostics, metadata={
            "max_abs_energy_error": 0.0, "termination": "outbound_radius",
            "E_orb_initial": float(diagnostics["E_orb"][0]),
        })
        _record_capture_diagnostics(system, result, 3.0, 0.01, 12.0)
        bound = result.metadata["endpoint_orbital_energy_upper_bound"]
        self.assertTrue(np.isfinite(bound))
        self.assertIn("quartic", result.metadata["endpoint_phase_bound_note"])
        harmonic = diagnostics["E_modes_harmonic"][0].sum()
        total = diagnostics["E_total"][0]
        position = state[:3]
        rng = np.random.default_rng(3197)
        for _ in range(32):
            # Draw arbitrary phases and mode populations at the SAME total
            # harmonic energy, retaining both coordinate and momentum parts.
            z = rng.normal(size=2*system.n_coords)
            z *= np.sqrt(2*harmonic)/np.linalg.norm(z)
            u = z[:system.n_coords].reshape(system.n_modes, 5)/system.omega[:, None]
            nonlinear_and_interaction = (self.direct_potential(position, u)
                + np.prod(system.mass)/np.linalg.norm(position)
                - np.sum(system.omega[:, None]**2*u*u)/2)
            possible_orbital = total-harmonic-nonlinear_and_interaction
            self.assertLessEqual(possible_orbital, bound+1e-14)

    def test_positive_certificate_and_negative_ray_are_not_confused(self):
        star = Star.load("MAMS0p15Msun", modes="f")
        positive = NonlinearCouplings.from_star(star, np.ones((1, 1, 1))*20,
                    beta=np.zeros((1, 1)), quartic=isotropic_quartic(5, 3))
        report = positive.boundedness_report(random_samples=0)
        self.assertEqual(report["status"], "strictly_positive_quartic")
        self.assertGreater(report["quartic_invariant_coefficient"], 0)
        self.assertEqual(report["method"], "single_multiplet_invariant")
        pair_positive = NonlinearCouplings.from_star(self.star, np.zeros((2, 2, 2)),
                    beta=np.zeros((2, 2)), quartic=isotropic_quartic(10, 3))
        pair_report = pair_positive.boundedness_report(random_samples=0)
        self.assertEqual(pair_report["status"], "strictly_positive_quartic")
        self.assertGreater(pair_report["quartic_pair_min_eigenvalue"], 0)
        negative = NonlinearCouplings.from_star(star, np.zeros((1, 1, 1)),
                    beta=np.zeros((1, 1)), quartic=isotropic_quartic(5, -3))
        report = negative.boundedness_report(random_samples=0)
        self.assertEqual(report["status"], "unbounded_quartic")
        direction = np.asarray(report["negative_direction"]).reshape(1, 5)
        self.assertLess(negative.quartic_energy(direction), 0)
        cubic = NonlinearCouplings.from_star(star, np.ones((1, 1, 1)))
        self.assertEqual(cubic.boundedness_report()["status"], "unbounded_cubic")

    def test_indefinite_pair_matrix_is_not_a_false_unboundedness_claim(self):
        # tr(A A B B)=||A B||_F^2 >=0, although its fully symmetric pair
        # matrix need not be positive. A negative matrix eigenvalue alone is
        # therefore not a directional unboundedness witness.
        tensor = mixed_quartic([0, 0, 0, 0, 1])
        coefficients = NonlinearCouplings.from_star(self.star, np.zeros((2, 2, 2)),
                        beta=np.zeros((2, 2)), quartic=tensor)
        report = coefficients.boundedness_report(random_samples=64)
        self.assertEqual(report["status"], "inconclusive")
        self.assertLess(report["quartic_pair_min_eigenvalue"], 0)

    def test_invalid_quartic_inputs_are_rejected(self):
        valid = mixed_quartic(self.strengths)
        for invalid in (valid[:-1], valid.astype(complex), valid*np.nan):
            with self.assertRaises(ValueError):
                NonlinearCouplings.from_star(self.star, self.kappa, quartic=invalid)
        asymmetric = valid.copy()
        asymmetric[0, 1, 2, 3] += 1
        with self.assertRaises(ValueError):
            NonlinearCouplings.from_star(self.star, self.kappa, quartic=asymmetric)
        anisotropic = np.zeros_like(valid)
        anisotropic[0, 0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "rotational"):
            NonlinearCouplings.from_star(self.star, self.kappa, quartic=anisotropic)


if __name__ == "__main__":
    unittest.main()

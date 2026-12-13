"""Independent angular-momentum checks for the canonical STF representation.

Run from any directory. No solver file is modified.
"""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
for directory in (HERE.parent / "PerTDE-binary", HERE.parent):
    if (directory / "binary_tides.py").exists():
        sys.path.insert(0, str(directory))
        break
from binary_tides import BASIS, BinaryTideCalculator, Star


def levi(i, j, k):
    if len({i, j, k}) < 3:
        return 0
    return 1 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1


def independent_J(u, p):
    """Explicit index sum, independent of solver's np.cross implementation."""
    value = np.zeros(3)
    for k in range(3):
        for i in range(3):
            for j in range(3):
                for ell in range(3):
                    value[k] += 2 * levi(k, i, j) * np.sum(u[:, i, ell] * p[:, j, ell])
    return value


def noether_J(u, p):
    generators = np.empty((3, 3, 3))
    for k in range(3):
        for i in range(3):
            for j in range(3):
                generators[k, i, j] = levi(i, k, j)
    return np.array([np.sum(p * (g @ u - u @ g)) for g in generators])


def main():
    calc = BinaryTideCalculator(Star.load("MAMS0p15Msun"), Star.load("MAMS1Msun"))
    rng = np.random.default_rng(290064)
    max_j_residual = 0.
    max_noether_residual = 0.
    max_torque_residual = 0.
    for _ in range(60):
        direction = rng.normal(size=3)
        R = direction / np.linalg.norm(direction) * (3 + 4*rng.random()) * calc.contact_radius
        V = rng.normal(size=3) * 0.1
        y = calc.initial_state(R, V)
        y[6:6+calc.n_coords] = rng.normal(size=calc.n_coords) * 1e-5
        y[6+calc.n_coords:] = rng.normal(size=calc.n_coords) * 1e-5
        _, _, u, p = calc.unpack(y)
        um = np.einsum("ka,aij->kij", u, BASIS)
        pm = np.einsum("ka,aij->kij", p, BASIS)
        j_reference = independent_J(um, pm)
        j_solver = calc.diagnostics(np.array([0.]), y[:, None])["J_modes"][0]
        scale = max(np.linalg.norm(j_reference), 1e-30)
        max_j_residual = max(max_j_residual, np.linalg.norm(j_solver-j_reference)/scale)
        max_noether_residual = max(max_noether_residual, np.linalg.norm(noether_J(um, pm)-j_reference)/scale)
        derivative = calc.rhs(0., y)
        pdot = derivative[6+calc.n_coords:].reshape(calc.n_modes, 5)
        pdotm = np.einsum("ka,aij->kij", pdot, BASIS)
        jdot_mode = independent_J(um, pdotm)
        jdot_orb = calc.mu * np.cross(R, derivative[3:6])
        # Use the analytic noncentral force to avoid loss of precision when
        # subtracting the much larger central monopole acceleration.
        n = R / np.linalg.norm(R)
        Q = calc.quadrupoles(u)
        jdot_orb_explicit = 3/np.linalg.norm(R)**3 * sum(
            calc.mass[1-a] * np.cross(n, Q[a] @ n) for a in (0, 1)
        )
        torque_scale = max(np.linalg.norm(jdot_orb_explicit), 1e-30)
        max_torque_residual = max(max_torque_residual,
            np.linalg.norm(jdot_mode+jdot_orb_explicit)/torque_scale)
        assert np.linalg.norm(jdot_orb-jdot_orb_explicit) < 2e-17

    # Pure m=2 mode, with principal axes rotating in the positive xy sense.
    y = calc.initial_state([4*calc.contact_radius, 0, 0], [0, 0, 0])
    amplitude = 1e-4
    omega = calc.omega[0]
    phase = .43
    _, _, u, p = calc.unpack(y)
    u[0, 1:3] = amplitude * np.array([np.cos(phase), np.sin(phase)])
    p[0, 1:3] = omega * amplitude * np.array([-np.sin(phase), np.cos(phase)])
    diag = calc.diagnostics(np.array([0.]), y[:, None])
    energy = diag["E_modes"][0].sum()
    ratio = diag["J_modes"][0, 2]/energy
    expected = 2/omega
    assert abs(ratio/expected-1) < 2e-15
    assert np.linalg.norm(diag["J_modes"][0, :2]) == 0
    p *= -1
    retrograde_ratio = calc.diagnostics(np.array([0.]), y[:, None])["J_modes"][0, 2]/energy
    assert abs(retrograde_ratio/expected+1) < 2e-15

    # Arbitrary radial-order amplitudes confined to the axisymmetric tensor.
    u[:] = 0
    p[:] = 0
    u[:, 0] = rng.normal(size=calc.n_modes) * 1e-5
    p[:, 0] = rng.normal(size=calc.n_modes) * 1e-5
    axisymmetric_j = calc.diagnostics(np.array([0.]), y[:, None])["J_modes"][0]
    assert np.linalg.norm(axisymmetric_j) == 0
    assert max_j_residual < 3e-15
    assert max_noether_residual < 3e-15
    assert max_torque_residual < 1e-10
    result = {
        "status": "passed",
        "n_random_states": 60,
        "n_modes": calc.n_modes,
        "max_relative_diagnostic_J_error": max_j_residual,
        "max_relative_noether_J_error": max_noether_residual,
        "max_relative_torque_balance_error": max_torque_residual,
        "prograde_Jz_over_E": float(ratio),
        "expected_2_over_omega": float(expected),
        "retrograde_Jz_over_E": float(retrograde_ratio),
        "axisymmetric_J": axisymmetric_j.tolist(),
    }
    print(json.dumps(result, indent=2))
    (HERE / "29_mode_angular_momentum_results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()

"""Independent tensor identities for a possible future damping extension.

This script changes no simulator and performs no dissipative evolution.
"""
import json
import numpy as np


def stf(a):
    s = 0.5 * (a + a.T)
    return s - np.trace(s) * np.eye(3) / 3


def torque(u, f):
    # Each tensor index contributes the same rotational Noether term.
    return 2 * sum((np.cross(u[:, i], f[:, i]) for i in range(3)),
                   start=np.zeros(3))


def rotation_generator(omega, u):
    x, y, z = omega
    w = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return w @ u - u @ w


def main():
    rng = np.random.default_rng(42064)
    errors = {"power_rotation_identity": 0., "isotropic_J_decay": 0.,
              "inertial_reservoir_balance": 0.,
              "corotating_reservoir_balance": 0.}
    min_heat = np.inf
    for _ in range(1000):
        u, p = stf(rng.normal(size=(3, 3))), stf(rng.normal(size=(3, 3)))
        omega = rng.normal(size=3)
        rate = rng.uniform(0.001, 2.)
        gu = rotation_generator(omega, u)
        j = torque(u, p)
        errors["power_rotation_identity"] = max(
            errors["power_rotation_identity"], abs(np.sum(p * gu) - omega @ j))
        f = -2 * rate * p
        errors["isotropic_J_decay"] = max(
            errors["isotropic_J_decay"], np.linalg.norm(torque(u, f) + 2 * rate * j))
        spin_dot = -torque(u, f)
        h_dot = np.sum(p * f)
        spin_energy_dot = omega @ spin_dot
        heat_dot = 2 * rate * np.sum(p * p) - spin_energy_dot
        errors["inertial_reservoir_balance"] = max(
            errors["inertial_reservoir_balance"], abs(h_dot + spin_energy_dot + heat_dot))
        relative_velocity = p - gu
        f = -2 * rate * relative_velocity
        spin_dot = -torque(u, f)
        heat_dot = 2 * rate * np.sum(relative_velocity**2)
        min_heat = min(min_heat, heat_dot)
        residual = np.sum(p * f) + omega @ spin_dot + heat_dot
        errors["corotating_reservoir_balance"] = max(
            errors["corotating_reservoir_balance"], abs(residual))
    result = {"samples": 1000, "seed": 42064, "max_absolute_residuals": errors,
              "minimum_corotating_heat_rate": float(min_heat),
              "simulator_modified": False, "damped_trajectory_simulated": False}
    assert max(errors.values()) < 1e-11
    assert min_heat >= 0
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Audit full-trajectory SO(3) covariance, including freely oscillating modes.

Run with: python audits/30_rotation_covariance.py
from binary_tides_work, or run this script by its absolute path.
"""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "binary_tides.py").exists() else HERE.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BASIS, BinaryTideCalculator, Star


def main():
    calc = BinaryTideCalculator(Star.load("MAMS0p15Msun", modes="f"),
                               Star.load("MAMS0p3Msun", modes="f"))
    axis = np.array([0.39, -0.72, 0.57])
    axis /= np.linalg.norm(axis)
    theta = 0.731
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    O = np.eye(3) + np.sin(theta)*cross + (1-np.cos(theta))*(cross @ cross)

    def rotate_stf(components):
        tensors = np.einsum("...a,aij->...ij", components, BASIS)
        rotated = np.einsum("ik,...kl,jl->...ij", O, tensors, O)
        return np.einsum("...ij,aij->...a", rotated, BASIS)

    def rotate_state(states):
        # State dimension last, allowing both vectors and sampled trajectories.
        result = np.array(states, copy=True)
        result[..., :3] = np.einsum("ij,...j->...i", O, states[..., :3])
        result[..., 3:6] = np.einsum("ij,...j->...i", O, states[..., 3:6])
        for start in (6, 6+calc.n_coords):
            source = states[..., start:start+calc.n_coords]
            shaped = source.reshape(source.shape[:-1]+(calc.n_modes, 5))
            result[..., start:start+calc.n_coords] = rotate_stf(shaped).reshape(source.shape)
        return result

    a = 4.5*calc.contact_radius
    y0 = calc.eccentric_initial_state(a, 0.35, mode_initialization="adiabatic")
    rng = np.random.default_rng(30064)
    # All five STF components are excited independently in each unequal star.
    # Include xz/yz components so this is not merely an in-plane rotation test.
    y0[6:6+calc.n_coords] += (2e-5/calc.omega[:, None]*rng.normal(size=(calc.n_modes, 5))).ravel()
    y0[6+calc.n_coords:] += (2e-5*rng.normal(size=(calc.n_modes, 5))).ravel()
    duration = 1.1*2*np.pi*np.sqrt(a**3/calc.total_mass)
    step = 0.07*2*np.pi/np.max(calc.omega)
    kwargs = dict(t_end=duration, samples=1201, rtol=2e-12, atol=2e-15, max_step=step)
    original = calc.run(y0, label="SO3_original", **kwargs)
    rotated = calc.run(rotate_state(y0), label="SO3_rotated", **kwargs)
    expected = rotate_state(original.y.T)
    actual = rotated.y.T

    def relative_max(actual, expected):
        return float(np.max(np.abs(actual-expected))/max(np.max(np.abs(expected)), 1e-30))

    errors = {}
    for name, selection in (("R", slice(0, 3)), ("V", slice(3, 6)),
                            ("u", slice(6, 6+calc.n_coords)),
                            ("p", slice(6+calc.n_coords, None))):
        errors[name] = relative_max(actual[:, selection], expected[:, selection])
    for name in ("E_total", "E_orb", "E_modes", "E_interaction",
                 "surface_displacement_upper_bound", "surface_enclosure_gap"):
        errors[name] = relative_max(rotated.diagnostics[name], original.diagnostics[name])
    for name in ("J_total", "J_orb", "J_modes"):
        expected_J = np.einsum("ij,tj->ti", O, original.diagnostics[name])
        errors[name] = relative_max(rotated.diagnostics[name], expected_J)
    expected_Q = np.einsum("ik,tAkl,jl->tAij", O, original.diagnostics["quadrupoles"], O)
    errors["quadrupoles"] = relative_max(rotated.diagnostics["quadrupoles"], expected_Q)
    result = {
        "stars": [s.name for s in calc.stars], "modes": "f", "samples": len(original.t),
        "initial_free_modes": True, "nonplanar_mode_components": True,
        "rotation_matrix": O.tolist(), "rotation_determinant": float(np.linalg.det(O)),
        "duration_code_time": duration, "initial_kepler_periods": 1.1,
        "min_separation_over_contact": float(original.diagnostics["separation"].min()/calc.contact_radius),
        "relative_max_errors": errors,
        "original_H_absolute_error": original.metadata["max_abs_energy_error"],
        "rotated_H_absolute_error": rotated.metadata["max_abs_energy_error"],
        "sampled_surface_note": "Fixed 14-direction sampled maximum intentionally excluded from covariance assertion.",
        "threshold": 2e-8,
        "passed": max(errors.values()) < 2e-8,
    }
    (HERE / "30_rotation_covariance.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    assert result["passed"]


if __name__ == "__main__":
    main()

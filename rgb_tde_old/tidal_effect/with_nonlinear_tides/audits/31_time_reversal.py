"""Independent short conservative reversal audit of the binary tide solver."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parent = Path(__file__).resolve().parents[1]
    default_repo = parent if (parent / "binary_tides.py").exists() else parent / "PerTDE-binary"
    parser.add_argument("--repo", type=Path, default=default_repo)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from binary_tides import BinaryTideCalculator, Star, TIME_SI

    calc = BinaryTideCalculator(Star.load("MAMS0p15Msun"), Star.load("MAMS0p3Msun"))
    rng = np.random.default_rng(313131)
    radius = 5 * calc.contact_radius
    n = np.array([1., .4, -.3])
    n /= np.linalg.norm(n)
    tangent = np.array([.2, -.1, 1.])
    tangent -= tangent.dot(n) * n
    tangent /= np.linalg.norm(tangent)
    vc = np.sqrt(calc.total_mass / radius)
    y0 = calc.initial_state(radius * n, vc * (.8 * tangent - .05 * n), "adiabatic")
    # Add independent free displacements and momenta in every STF coordinate.
    # Their energy norm before addition to the driven initial tide is known.
    z = rng.normal(size=(2, calc.n_modes, 5))
    free_energy = 1e-7 * sum(s.binding_energy for s in calc.stars)
    z *= np.sqrt(2 * free_energy / np.sum(z*z))
    y0[6:6+calc.n_coords] += (z[0] / calc.omega[:, None]).ravel()
    y0[6+calc.n_coords:] += z[1].ravel()

    reversal = np.ones(calc.size)
    reversal[3:6] = -1
    reversal[6+calc.n_coords:] = -1
    fy = calc.rhs(0, y0)
    parity = calc.rhs(0, reversal*y0) + reversal*fy
    d = calc.diagnostics(np.array([0., 0.]), np.column_stack((y0, reversal*y0)))
    period = 2*np.pi*np.sqrt(radius**3 / calc.total_mass)
    duration = .1*period
    shortest_period = 2*np.pi/calc.omega.max()

    rows = []
    for rtol, atol in [(1e-9, 1e-14), (1e-12, 1e-17)]:
        forward = calc.run(y0, duration, samples=301, rtol=rtol, atol=atol,
                           max_step=.1*shortest_period, label="reversal_forward")
        backward = calc.run(reversal*forward.y[:, -1], duration, samples=301,
                            rtol=rtol, atol=atol, max_step=.1*shortest_period,
                            label="reversal_backward")
        target = reversal*y0
        residual = backward.y[:, -1] - target
        _, _, u0, p0 = calc.unpack(y0)
        _, _, du, dp = calc.unpack(residual)
        mode_norm = np.sqrt(np.sum((calc.omega[:, None]*u0)**2+p0**2))
        # Match physical epochs in the entire retraced trajectory as well.
        path_residual = backward.y - reversal[:, None]*forward.y[:, ::-1]
        path_du = path_residual[6:6+calc.n_coords].T.reshape(-1, calc.n_modes, 5)
        path_dp = path_residual[6+calc.n_coords:].T.reshape(-1, calc.n_modes, 5)
        rows.append({
            "rtol": rtol, "atol": atol,
            "forward_steps": forward.metadata["accepted_steps"],
            "backward_steps": backward.metadata["accepted_steps"],
            "position_error_over_initial_radius": float(np.linalg.norm(residual[:3])/radius),
            "velocity_error_over_initial_speed": float(np.linalg.norm(residual[3:6])/np.linalg.norm(y0[3:6])),
            "mode_displacement_energy_norm_relative_error": float(np.linalg.norm(calc.omega[:, None]*du)/mode_norm),
            "mode_momentum_energy_norm_relative_error": float(np.linalg.norm(dp)/mode_norm),
            "combined_mode_energy_norm_relative_error": float(np.sqrt(np.sum((calc.omega[:, None]*du)**2+dp**2))/mode_norm),
            "max_retraced_position_error_over_initial_radius": float(np.linalg.norm(path_residual[:3], axis=0).max()/radius),
            "max_retraced_mode_energy_norm_relative_error": float(np.sqrt(np.sum((calc.omega[None, :, None]*path_du)**2+path_dp**2, axis=(1, 2))).max()/mode_norm),
            "minimum_forward_separation_over_contact": float(forward.diagnostics["separation"].min()/calc.contact_radius),
            "max_forward_surface_displacement_bound": forward.metadata["max_surface_displacement_bound"],
            "forward_energy_drift_over_exchange": forward.metadata["energy_error_over_exchange_scale"],
            "backward_energy_drift_over_exchange": backward.metadata["energy_error_over_exchange_scale"],
            "forward_relative_J_drift": forward.metadata["relative_angular_momentum_error"],
            "backward_relative_J_drift": backward.metadata["relative_angular_momentum_error"],
            "forward_termination": forward.metadata["termination"],
            "backward_termination": backward.metadata["termination"],
        })

    report = {
        "seed": 313131,
        "stars": [s.name for s in calc.stars],
        "mode_counts": [len(s.omega) for s in calc.stars],
        "state_dimension": calc.size,
        "initial_R": y0[:3].tolist(), "initial_V": y0[3:6].tolist(),
        "free_excitation_energy": float(free_energy),
        "one_leg_duration_code_units": float(duration),
        "one_leg_duration_seconds": float(duration*TIME_SI),
        "duration_over_local_circular_period": .1,
        "shortest_mode_period_code_units": float(shortest_period),
        "rhs_reversal_parity_max_abs": float(np.max(np.abs(parity))),
        "H_reversal_even_absolute_difference": float(abs(d["E_total"][1]-d["E_total"][0])),
        "J_reversal_odd_residual_norm": float(np.linalg.norm(d["J_total"][1]+d["J_total"][0])),
        "cases": rows,
    }
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

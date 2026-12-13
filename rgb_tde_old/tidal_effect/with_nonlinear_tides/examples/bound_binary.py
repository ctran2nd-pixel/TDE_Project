"""Two deformable stars on an initially eccentric bound orbit.

Run from the project root with ``python -m examples.bound_binary``.
Defaults reproduce the supplied eight-period, 0.15 + 0.15 solar-mass run.
"""

from pathlib import Path

import numpy as np

from binary_tides import BinarySystem, Star, TIME_SI, NonlinearCouplings

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results"


def run(
    star1="MAMS0p15Msun",
    star2="MAMS0p15Msun",
    modes="all",
    semimajor_axis_radii=6.0,
    eccentricity=0.4,
    periods=8.0,
    rtol=1e-10,
    atol=2e-13,
    max_step_dyn=0.12,
    output=DEFAULT_OUTPUT,
    nonlinear_files=None,
):
    """Run the coupled binary and a matching point-mass control.

    Semimajor axis is measured in the first star's radius. The step cap is
    measured in its dynamical time. Return the coupled Simulation after saving
    both trajectories. The control uses the same initial orbital elements.
    """
    # 1. Load the backgrounds and construct the two physical systems.
    primary = Star.load(star1, modes=modes)
    secondary = Star.load(star2, modes=modes)
    coefficients = None if nonlinear_files is None else tuple(
        NonlinearCouplings.load(path, star)
        for path, star in zip(nonlinear_files, (primary, secondary))
    )
    binary = BinarySystem(primary, secondary, nonlinear=coefficients)
    point_mass = BinarySystem(Star.load(star1, modes="none"), Star.load(star2, modes="none"))

    # 2. Convert the orbital parameters and time scales into code units.
    semimajor_axis = semimajor_axis_radii * primary.radius
    period = 2 * np.pi * np.sqrt(semimajor_axis**3 / binary.total_mass)
    duration = periods * period
    dynamical_time = np.sqrt(primary.radius**3 / primary.mass)
    solver_options = {"rtol": rtol, "atol": atol, "max_step": max_step_dyn * dynamical_time}

    # 3. Start at apocenter with instantaneous adiabatic mode coordinates.
    initial = binary.eccentric_initial_state(semimajor_axis, eccentricity)
    control_initial = point_mass.eccentric_initial_state(semimajor_axis, eccentricity)

    # 4. Integrate both systems over the same physical interval.
    result = binary.run(initial, duration, samples=4801, label="bound_binary", **solver_options)
    control = point_mass.run(
        control_initial,
        duration,
        samples=2401,
        label="binary_point_mass",
        **solver_options,
    )

    # 5. Record inputs and the measured pericenter advance.
    result.metadata.update(
        {
            "initial_a_over_Rstar1": semimajor_axis_radii,
            "initial_osculating_e": eccentricity,
            "Kepler_period_seconds": period * TIME_SI,
            "mode_initialization": "instantaneous adiabatic q and qdot",
            "requested_Kepler_periods": periods,
            "orbital_energy_always_negative": bool(np.all(result.diagnostics["E_orb"] < 0)),
        }
    )
    pericenter_angles = np.unwrap(result.metadata["pericenter_angles"])
    if len(pericenter_angles) > 1:
        result.metadata["mean_apsidal_advance_degrees"] = float(
            np.rad2deg(np.mean(np.diff(pericenter_angles)))
        )

    # 6. Save state arrays and readable metadata.
    output = Path(output)
    result.save(output / "binary.npz")
    control.save(output / "binary_point_mass.npz")
    return result


if __name__ == "__main__":
    result = run()
    print(f"Saved bound binary and control to {DEFAULT_OUTPUT}")
    print(f"Duration: {result.metadata['duration_seconds'] / 3600:.3f} hours")

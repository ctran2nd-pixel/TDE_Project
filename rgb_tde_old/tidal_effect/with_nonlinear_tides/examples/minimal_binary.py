"""A minimal complete simulation. Read this file first.

Run from the project root with ``python -m examples.minimal_binary``.
This example exposes the physical steps without controls or report assembly.
"""

from pathlib import Path

import numpy as np

from binary_tides import BinarySystem, Star


def main():
    # Load the two fixed stellar backgrounds and their quadrupole modes.
    primary = Star.load("MAMS0p15Msun")
    secondary = Star.load("MAMS0p15Msun")
    binary = BinarySystem(primary, secondary)

    # Specify an osculating ellipse in G = M_sun = R_sun = 1 units.
    semimajor_axis = 6 * primary.radius
    eccentricity = 0.4
    period = 2 * np.pi * np.sqrt(semimajor_axis**3 / binary.total_mass)
    initial_state = binary.eccentric_initial_state(semimajor_axis, eccentricity)

    # Evolve the orbit and both stars' modes together for eight periods.
    dynamical_time = np.sqrt(primary.radius**3 / primary.mass)
    result = binary.run(
        initial_state,
        8 * period,
        samples=4801,
        rtol=1e-10,
        atol=2e-13,
        max_step=0.12 * dynamical_time,
    )

    output = Path(__file__).resolve().parents[1] / "results" / "minimal_binary.npz"
    result.save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

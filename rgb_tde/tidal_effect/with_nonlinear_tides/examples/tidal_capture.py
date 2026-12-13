"""First close encounter of two initially unexcited deformable stars.

Run from the project root with ``python -m examples.tidal_capture``.
The calculation ends at the finite outgoing measurement radius. It records
first-pass binding and an inferred Kepler orbit at that endpoint.
"""

from pathlib import Path

import numpy as np

from binary_tides import BinarySystem, Star, TIME_SI, VELOCITY_SI, ENERGY_SI, NonlinearCouplings

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results"


def run(
    star1="MAMS0p15Msun",
    star2="MAMS0p15Msun",
    modes="all",
    pericenter_radii=3.0,
    v_infinity_kms=None,
    start_radius_radii=60.0,
    rtol=1e-10,
    atol=2e-13,
    max_step_dyn=0.12,
    output=DEFAULT_OUTPUT,
    nonlinear_files=None,
):
    """Run the coupled encounter and its point-mass control.

    Radii are measured in the first star's radius. A None incoming speed
    selects v_infinity = 0.02 sqrt(M1/R1) in code units. Return the coupled
    Simulation after saving both trajectories.
    """
    # 1. Load the backgrounds and construct both systems.
    primary = Star.load(star1, modes=modes)
    secondary = Star.load(star2, modes=modes)
    coefficients = None if nonlinear_files is None else tuple(
        NonlinearCouplings.load(path, star)
        for path, star in zip(nonlinear_files, (primary, secondary))
    )
    binary = BinarySystem(primary, secondary, nonlinear=coefficients)
    point_mass = BinarySystem(Star.load(star1, modes="none"), Star.load(star2, modes="none"))

    # 2. Convert the encounter parameters into code units.
    if v_infinity_kms is None:
        incoming_speed = 0.02 * np.sqrt(primary.mass / primary.radius)
    else:
        incoming_speed = v_infinity_kms * 1000 / VELOCITY_SI
    pericenter = pericenter_radii * primary.radius
    start_radius = start_radius_radii * primary.radius
    time_limit = 3 * np.sqrt(start_radius**3 / binary.total_mass)
    dynamical_time = np.sqrt(primary.radius**3 / primary.mass)
    solver_options = {"rtol": rtol, "atol": atol, "max_step": max_step_dyn * dynamical_time}

    # 3. Start on an incoming orbit with u = p = 0 at finite separation.
    initial = binary.encounter_initial_state(pericenter, incoming_speed, start_radius)
    control_initial = point_mass.encounter_initial_state(
        pericenter, incoming_speed, start_radius
    )

    # 4. Stop at the outgoing radius, contact, or the time cap.
    result = binary.run(
        initial,
        time_limit,
        samples=3601,
        outbound_radius=start_radius,
        label="tidal_capture",
        **solver_options,
    )
    control = point_mass.run(
        control_initial,
        time_limit,
        samples=2401,
        outbound_radius=start_radius,
        label="capture_point_mass",
        **solver_options,
    )

    # 5. Evaluate capture diagnostics at the actual endpoint.
    _record_capture_diagnostics(
        binary, result, pericenter_radii, incoming_speed, start_radius_radii
    )

    # 6. Save state arrays and readable metadata.
    output = Path(output)
    result.save(output / "capture.npz")
    control.save(output / "capture_point_mass.npz")
    return result


def _record_capture_diagnostics(
    binary, result, pericenter_radii, incoming_speed, start_radius_radii
):
    """Measure binding and infer endpoint elements without extending the orbit.

    The interaction bound fixes the outgoing mode energies and separation.
    Ten times the measured energy drift is a numerical diagnostic margin.
    It is not a rigorous integration-error bound.
    """
    diagnostics = result.diagnostics
    metadata = result.metadata
    primary = binary.stars[0]
    stellar_energy = primary.mass**2 / primary.radius
    outgoing_energy = diagnostics["E_orb"][-1]
    outgoing_interaction = diagnostics["E_interaction"][-1]
    numerical_margin = 10 * metadata["max_abs_energy_error"]
    binding_margin = abs(outgoing_interaction) + numerical_margin
    reached_outgoing_radius = metadata["termination"] == "outbound_radius"

    # The initial expression is the linear interaction bound. The nonlinear
    # branch below uses harmonic energy, which remains nonnegative.
    energy_name = "E_modes" if binary.nonlinear is None else "E_modes_harmonic"
    interaction_bound = float(
        sum(
            np.sqrt(
                6
                * diagnostics[energy_name][-1, star_index]
                * star.lambda_static
                * binary.mass[1 - star_index] ** 2
                / diagnostics["separation"][-1] ** 6
            )
            for star_index, star in enumerate(binary.stars)
        )
    )
    upper_endpoint_energy = float(
        outgoing_energy + outgoing_interaction + interaction_bound + numerical_margin
    )
    phase_note = (
        "Upper bound at fixed per-star outgoing mode energies and separation, "
        "not necessarily attainable by phases and not a bound on future energy exchange."
    )
    if binary.nonlinear is not None:
        # At fixed harmonic mode energies the intrinsic nonlinear energy can
        # vary with phase. Bound it and the full quadrupole interaction.
        harmonic = diagnostics["E_modes_harmonic"][-1]
        interaction_bound = 0.0
        cubic_bound = 0.0
        quartic_bound = 0.0
        for index, (star, coefficients) in enumerate(zip(binary.stars, binary.nonlinear)):
            twice_energy = 2 * harmonic[index]
            weighted_beta = np.abs(coefficients.beta) / np.outer(star.omega, star.omega)
            q2_bound = twice_energy * (np.linalg.norm(weighted_beta, 2) if len(star.omega) else 0.)
            q1_bound = np.sqrt(4 * harmonic[index] * star.lambda_static)
            field_norm = np.sqrt(6) * binary.mass[1-index] / diagnostics["separation"][-1]**3
            interaction_bound += 0.5 * field_norm * (q1_bound + q2_bound)
            denom = np.einsum("n,m,p->nmp", star.omega, star.omega, star.omega)
            cubic_bound += np.linalg.norm(coefficients.kappa / denom) * twice_energy**1.5 / 6
            if coefficients.has_quartic:
                omega = np.repeat(star.omega, 5)
                weighted_quartic = coefficients.quartic / (
                    omega[:, None, None, None] * omega[None, :, None, None]
                    * omega[None, None, :, None] * omega[None, None, None, :])
                # Cauchy-Schwarz and sum_i (omega_i u_i)^2 <= 2 E_harmonic.
                quartic_bound += np.linalg.norm(weighted_quartic) * twice_energy**2 / 24
        upper_endpoint_energy = float(outgoing_energy + outgoing_interaction
            + diagnostics["E_modes_cubic"][-1].sum() + cubic_bound
            + diagnostics.get("E_modes_quartic", np.zeros_like(diagnostics["E_modes"]))[-1].sum()
            + quartic_bound
            + interaction_bound + numerical_margin)
        phase_note = (
            "Bound only at fixed outgoing harmonic energies and separation, including "
            "bounds on cubic and quartic internal energy and the quadratic quadrupole. "
            "Harmonic energies are not conserved by nonlinear evolution."
        )
    metadata.update(
        {
            "nominal_rp_over_Rstar1": pericenter_radii,
            "v_infinity_kms": incoming_speed * VELOCITY_SI / 1000,
            "start_and_outbound_radius_over_Rstar1": start_radius_radii,
            "mode_initialization": "zero modes and velocities at finite incoming separation",
            "first_pass_capture": bool(
                reached_outgoing_radius and outgoing_energy < -binding_margin
            ),
            "capture_energy_margin_with_interaction_and_error": float(
                -outgoing_energy - binding_margin
            ),
            "permanent_capture_established": False,
            "outgoing_interaction_phase_bound": interaction_bound,
            "endpoint_orbital_energy_upper_bound": upper_endpoint_energy,
            "endpoint_phase_robust_binding": bool(
                reached_outgoing_radius and upper_endpoint_energy < 0
            ),
            "endpoint_phase_bound_note": phase_note,
            "E_orb_initial_in_stellar_units": metadata["E_orb_initial"] / stellar_energy,
            "E_orb_final_in_stellar_units": float(outgoing_energy / stellar_energy),
            "energy_transferred_to_modes_joule": float(
                diagnostics["E_modes"][-1].sum() * ENERGY_SI
            ),
        }
    )

    if outgoing_energy < 0:
        semimajor_axis = -np.prod(binary.mass) / (2 * outgoing_energy)
        eccentricity = float(diagnostics["eccentricity"][-1])
        metadata.update(
            {
                "outgoing_osculating_a_over_Rstar1": float(semimajor_axis / primary.radius),
                "outgoing_osculating_e": eccentricity,
                "inferred_Kepler_return_period_days": float(
                    2 * np.pi * np.sqrt(semimajor_axis**3 / binary.total_mass) * TIME_SI / 86400
                ),
                "inferred_apocenter_over_Rstar1": float(
                    semimajor_axis * (1 + eccentricity) / primary.radius
                ),
                "return_period_note": "Point-mass inference from outgoing elements, not a simulated return.",
            }
        )


if __name__ == "__main__":
    result = run()
    print(f"Saved encounter and control to {DEFAULT_OUTPUT}")
    print(f"First-pass capture: {result.metadata['first_pass_capture']}")

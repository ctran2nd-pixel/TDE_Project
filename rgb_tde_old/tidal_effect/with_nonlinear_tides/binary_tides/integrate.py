"""Adaptive time integration, stopping events, and conservation summaries.

The physical equations live in system.py. This module supplies DOP853 with
those equations, locates events, samples its interpolant, and measures drift.
"""

import time

import numpy as np
from scipy.integrate import solve_ivp

from .diagnostics import compute_diagnostics
from .result import Simulation
from .units import TIME_SI, ENERGY_SI, ANGULAR_MOMENTUM_SI


def _validate_run(system, initial_state, end_time, samples, rtol, atol, max_step):
    if (
        not np.isfinite(end_time)
        or end_time <= 0
        or not isinstance(samples, (int, np.integer))
        or samples < 2
        or np.shape(initial_state) != (system.size,)
        or not np.all(np.isfinite(initial_state))
    ):
        raise ValueError("Invalid time span, sample count, or initial state shape")
    if np.linalg.norm(initial_state[:3]) <= system.contact_radius:
        raise ValueError("Initial state must start outside surface contact")
    if not 0 < rtol < 1 or not 0 < atol < 1 or not max_step > 0:
        raise ValueError("Require positive tolerances below one and positive max_step")


def _events(system, outbound_radius):
    """Create contact, optional outgoing-radius, and pericenter events.

    Contact uses the sum of undeformed radii. Pericenter is always last.
    direction selects the sign of the event-function crossing.
    """

    def contact(time, state):
        return np.linalg.norm(state[:3]) - system.contact_radius

    contact.terminal = True
    contact.direction = -1
    events = [contact]

    if outbound_radius is not None:
        if not np.isfinite(outbound_radius) or outbound_radius <= system.contact_radius:
            raise ValueError("Outbound radius must be outside contact")

        def outbound(time, state):
            return np.linalg.norm(state[:3]) - outbound_radius

        outbound.terminal = True
        outbound.direction = 1
        events.append(outbound)

    def pericenter(time, state):
        position, velocity = state[:3], state[3:6]
        return np.dot(position, velocity) / np.linalg.norm(position)

    pericenter.terminal = False
    pericenter.direction = 1
    events.append(pericenter)
    return events


def _metadata(system, solution, times, diagnostics, controls, elapsed, outbound_radius, label):
    """Summarize numerical drift, events, and model choices without changing states."""
    total_mode_energy = diagnostics["E_modes"].sum(axis=1)
    orbital_energy = diagnostics["E_orb"]
    energy_scale = max(abs(orbital_energy[0]), float(total_mode_energy.max()), 1e-30)
    exchange_scale = max(
        float(np.max(np.abs(orbital_energy - orbital_energy[0]))),
        float(np.max(np.abs(total_mode_energy - total_mode_energy[0]))),
        1e-30,
    )
    total_energy = diagnostics["E_total"]
    energy_error = float(np.max(np.abs(total_energy - total_energy[0])))
    total_angular_momentum = diagnostics["J_total"]
    momentum_scale = max(np.linalg.norm(total_angular_momentum[0]), 1e-30)
    momentum_error = np.linalg.norm(
        total_angular_momentum - total_angular_momentum[0], axis=1
    ).max()

    if len(solution.t_events[0]):
        termination = "contact"
    elif outbound_radius is not None and len(solution.t_events[1]):
        termination = "outbound_radius"
    else:
        termination = "time_limit"

    metadata = {
        "label": label,
        "model": "Newtonian conservative monopole-quadrupole dynamical tides",
        "star_names": [star.name for star in system.stars],
        "masses_msun": system.mass.tolist(),
        "radii_rsun": [star.radius for star in system.stars],
        "mode_orders": [star.n_pg.tolist() for star in system.stars],
        "rtol": controls["rtol"],
        "atol": controls["atol"],
        "max_step": float(controls["max_step"]) if np.isfinite(controls["max_step"]) else None,
        "nfev": solution.nfev,
        "accepted_steps": len(solution.t) - 1,
        "integration_seconds": elapsed,
        "termination": termination,
        "time_unit_seconds": TIME_SI,
        "energy_unit_joule": ENERGY_SI,
        "angular_momentum_unit_si": ANGULAR_MOMENTUM_SI,
        "duration_seconds": float(times[-1] * TIME_SI),
        "minimum_sampled_separation_rsun": float(diagnostics["separation"].min()),
        "max_abs_energy_error": energy_error,
        "energy_reference_scale": energy_scale,
        "energy_exchange_scale": exchange_scale,
        "energy_error_over_reference_scale": energy_error / energy_scale,
        "energy_error_over_exchange_scale": energy_error / exchange_scale,
        "relative_angular_momentum_error": float(momentum_error / momentum_scale),
        "E_orb_initial": float(orbital_energy[0]),
        "E_orb_final": float(orbital_energy[-1]),
        "E_modes_final": diagnostics["E_modes"][-1].tolist(),
        "E_interaction_final": float(diagnostics["E_interaction"][-1]),
        "max_mode_binding_fraction": diagnostics["mode_binding_fraction"].max(axis=0).tolist(),
        "max_rms_displacement_fraction": diagnostics["rms_displacement_fraction"]
        .max(axis=0)
        .tolist(),
        "max_sampled_surface_displacement": diagnostics["surface_displacement_sampled"]
        .max(axis=0)
        .tolist(),
        "max_surface_displacement_bound": diagnostics["surface_displacement_upper_bound"]
        .max(axis=0)
        .tolist(),
        "minimum_surface_enclosure_gap_rsun": float(diagnostics["surface_enclosure_gap"].min()),
        "pericenter_times": solution.t_events[-1].tolist(),
        "pericenter_radii_rsun": [
            float(np.linalg.norm(state[:3])) for state in solution.y_events[-1]
        ],
        "pericenter_angles": [
            float(np.arctan2(state[1], state[0])) for state in solution.y_events[-1]
        ],
    }
    if system.nonlinear is not None:
        has_quartic = any(c.has_quartic for c in system.nonlinear)
        metadata["tidal_model"] = (
            "weak nonlinear quadrupole modes through quartic stellar energy"
            if has_quartic else "leading weak nonlinear quadrupole modes"
        )
        metadata["stellar_potential_orders"] = [
            4 if c.has_quartic else (3 if np.any(c.kappa) else 2)
            for c in system.nonlinear
        ]
        metadata["nonlinear_coefficient_provenance"] = [c.provenance for c in system.nonlinear]
        metadata["nonlinear_stellar_fingerprints"] = [c.fingerprint for c in system.nonlinear]
        metadata["multipole_truncation"] = "monopole-quadrupole"
        metadata["nonlinear_domain"] = (
            "Cubic and optional quartic internal potential with quadratic physical mass quadrupole. "
            "Requires small material strain and controlled truncation. "
            "A positive quartic form does not validate large displacement. "
            "No dissipation or disruption model."
        )
        harmonic = diagnostics["E_modes_harmonic"]
        cubic = diagnostics["E_modes_cubic"]
        metadata["max_cubic_to_harmonic_energy_ratio"] = np.max(
            np.abs(cubic) / np.maximum(harmonic, 1e-30), axis=0
        ).tolist()
        quartic = diagnostics["E_modes_quartic"]
        metadata["max_quartic_to_harmonic_energy_ratio"] = np.max(
            np.abs(quartic) / np.maximum(harmonic, 1e-30), axis=0
        ).tolist()
        metadata["stellar_polynomial_boundedness"] = [
            c.boundedness_report() for c in system.nonlinear
        ]
    return metadata


def integrate(
    system,
    initial_state,
    end_time,
    samples=2001,
    rtol=1e-10,
    atol=1e-12,
    max_step=np.inf,
    outbound_radius=None,
    label="simulation",
):
    """Integrate a BinarySystem and return a Simulation.

    samples specifies a uniform output grid. DOP853 chooses its own internal
    steps subject to max_step. A terminal event may shorten end_time.
    """
    _validate_run(system, initial_state, end_time, samples, rtol, atol, max_step)
    events = _events(system, outbound_radius)
    controls = {"rtol": rtol, "atol": atol, "max_step": max_step}

    started = time.perf_counter()
    solution = solve_ivp(
        system.rhs,
        (0, end_time),
        initial_state,
        method="DOP853",
        dense_output=True,
        events=events,
        **controls,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    times = np.linspace(0, solution.t[-1], samples)
    states = solution.sol(times)
    diagnostics = compute_diagnostics(system, times, states)
    metadata = _metadata(
        system,
        solution,
        times,
        diagnostics,
        controls,
        time.perf_counter() - started,
        outbound_radius,
        label,
    )
    return Simulation(times, states, diagnostics, metadata)

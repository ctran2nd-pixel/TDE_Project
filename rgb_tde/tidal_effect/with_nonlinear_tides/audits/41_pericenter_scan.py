"""Focused three-point pericenter comparison using the final capture baseline."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

AUDITS = Path(__file__).resolve().parent
PACKAGE = AUDITS.parent if (AUDITS.parent / "binary_tides.py").exists() else AUDITS.parent / "PerTDE-binary"
sys.path.insert(0, str(PACKAGE))
from binary_tides import BinaryTideCalculator, Star, VELOCITY_SI


def main():
    baseline = json.loads((PACKAGE / "results" / "capture.json").read_text())
    star = Star.load("MAMS0p15Msun", modes="all")
    system = BinaryTideCalculator(star, star)
    tdyn = np.sqrt(star.radius**3 / star.mass)
    estar = star.mass**2 / star.radius
    start = 60 * star.radius
    # Retain the unrounded baseline velocity so that only pericenter changes.
    vinf = baseline["v_infinity_kms"] * 1000 / VELOCITY_SI
    time_limit = 3 * np.sqrt(start**3 / system.total_mass)
    rows = []
    for rp in (3.0, 3.5, 4.0):
        if rp == 3.0:
            metadata = baseline
            origin = "results/capture.json baseline"
        else:
            simulation = system.run(
                system.encounter_initial_state(rp * star.radius, vinf, start),
                time_limit,
                samples=3601,
                rtol=1e-10,
                atol=2e-13,
                max_step=.12 * tdyn,
                outbound_radius=start,
                label=f"audit_41_rp_{rp:g}",
            )
            metadata = simulation.metadata
            origin = "new integration"
        outgoing = metadata["E_orb_final"]
        error_margin = abs(metadata["E_interaction_final"]) + 10 * metadata["max_abs_energy_error"]
        if outgoing < -error_margin and metadata["termination"] == "outbound_radius":
            classification = "first-pass bound"
        elif outgoing > error_margin and metadata["termination"] == "outbound_radius":
            classification = "outgoing unbound"
        else:
            classification = "unresolved"
        rows.append({
            "nominal_rp_over_Rstar": rp,
            "actual_rp_over_Rstar": min(metadata["pericenter_radii_rsun"]) / star.radius,
            "E_orb_initial_global": metadata["E_orb_initial"],
            "E_orb_out_global": outgoing,
            "E_orb_out_over_Estar": outgoing / estar,
            "E_modes_out_total_global": sum(metadata["E_modes_final"]),
            "E_modes_out_each_over_Estar": metadata["E_modes_final"][0] / estar,
            "E_interaction_out_global": metadata["E_interaction_final"],
            "energy_margin_global": error_margin,
            "max_abs_energy_error_global": metadata["max_abs_energy_error"],
            "relative_J_error": metadata["relative_angular_momentum_error"],
            "max_surface_displacement_bound_over_Rstar": max(metadata["max_surface_displacement_bound"]),
            "min_surface_enclosure_gap_over_Rstar": metadata["minimum_surface_enclosure_gap_rsun"] / star.radius,
            "max_mode_binding_fraction": max(metadata["max_mode_binding_fraction"]),
            "duration_seconds": metadata["duration_seconds"],
            "termination": metadata["termination"],
            "classification": classification,
            "origin": origin,
        })
    output = {
        "star": star.name,
        "modes_per_star": len(star.n_pg),
        "mass_msun": star.mass,
        "radius_rsun": star.radius,
        "energy_unit": "G Msun^2 / Rsun",
        "stellar_energy_in_global_units": estar,
        "v_infinity_kms": baseline["v_infinity_kms"],
        "start_and_outbound_radius_over_Rstar": 60,
        "rtol": 1e-10,
        "atol": 2e-13,
        "max_step_over_tdyn": .12,
        "samples": 3601,
        "rows": rows,
    }
    (AUDITS / "41_pericenter_scan.json").write_text(json.dumps(output, indent=2) + "\n")
    with (AUDITS / "41_pericenter_scan.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

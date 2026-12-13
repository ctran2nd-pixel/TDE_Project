"""Small first-passage speed scan, without claiming a precise threshold."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star, VELOCITY_SI


def main():
    star = Star.load("MAMS0p15Msun", modes="all")
    system = BinaryTideCalculator(star, star)
    tdyn = np.sqrt(star.radius**3 / star.mass)
    estar = star.mass**2 / star.radius
    start = 60 * star.radius
    speeds = [.02 * np.sqrt(star.mass / star.radius) * VELOCITY_SI / 1000,
              15., 20., 25.]
    rows = []
    for speed in speeds:
        y0 = system.encounter_initial_state(3 * star.radius,
                                            speed * 1000 / VELOCITY_SI, start)
        result = system.run(y0, 3 * np.sqrt(start**3 / system.total_mass),
                            samples=1201, outbound_radius=start,
                            label=f"speed_scan_{speed:.6f}_kms", rtol=1e-10,
                            atol=2e-13, max_step=.12 * tdyn)
        d, m = result.diagnostics, result.metadata
        eout = float(d["E_orb"][-1])
        margin = abs(float(d["E_interaction"][-1])) + 10 * m["max_abs_energy_error"]
        row = dict(v_infinity_kms=speed,
                   E_orb_initial_stellar=m["E_orb_initial"] / estar,
                   E_orb_out_stellar=eout / estar,
                   E_modes_out_stellar=float(d["E_modes"][-1].sum()) / estar,
                   E_interaction_out_stellar=float(d["E_interaction"][-1]) / estar,
                   capture_margin_stellar=(-eout - margin) / estar,
                   first_pass_capture=bool(m["termination"] == "outbound_radius" and eout < -margin),
                   actual_rp_over_Rstar=min(m["pericenter_radii_rsun"]) / star.radius,
                   termination=m["termination"],
                   max_abs_energy_error_stellar=m["max_abs_energy_error"] / estar,
                   relative_angular_momentum_error=m["relative_angular_momentum_error"],
                   min_surface_enclosure_gap_over_Rstar=m["minimum_surface_enclosure_gap_rsun"] / star.radius,
                   duration_seconds=m["duration_seconds"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    payload = dict(model="Equal 0.15 Msun stars, both all 11 l=2 modes, conservative linear dynamical tides",
                   nominal_rp_over_Rstar=3, start_and_outbound_over_Rstar=60,
                   rtol=1e-10, atol=2e-13, max_step_over_tdyn=.12,
                   energy_unit="G Mstar^2 / Rstar",
                   limitation="First-passage outcomes only. Neither a precise critical speed nor permanent capture is established.",
                   results=rows)
    (HERE / "40_capture_speed_scan.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (HERE / "40_capture_speed_scan.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

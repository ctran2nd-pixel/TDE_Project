"""Compare dense-output sampling while holding adaptive integration fixed."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "binary_tides.py").exists():
    ROOT = ROOT / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star


def main():
    star = Star.load()
    calc = BinaryTideCalculator(star, Star.load())
    tdyn = np.sqrt(star.radius**3/star.mass)
    start = 60*star.radius
    y0 = calc.encounter_initial_state(3*star.radius,
                                    .02*np.sqrt(star.mass/star.radius), start)
    common = dict(t_end=3*np.sqrt(start**3/calc.total_mass),
                  outbound_radius=start, rtol=1e-10, atol=2e-13,
                  max_step=.12*tdyn)
    low = calc.run(y0, samples=301, **common)
    high = calc.run(y0, samples=3601, **common)
    info = {"settings": {"samples": [301, 3601], "modes_per_star": len(star.omega),
                         "rtol": common["rtol"], "atol": common["atol"],
                         "max_step_over_tdyn": .12},
            "common_time_max_abs_difference": float(np.max(np.abs(low.t-high.t[::12]))),
            "common_state_max_abs_difference": float(np.max(np.abs(low.y-high.y[:, ::12]))),
            "final_state_bitwise_identical": bool(np.array_equal(low.y[:, -1], high.y[:, -1])),
            "pericenter_time_bitwise_identical": low.metadata["pericenter_times"] == high.metadata["pericenter_times"],
            "pericenter_radius_bitwise_identical": low.metadata["pericenter_radii_rsun"] == high.metadata["pericenter_radii_rsun"],
            "outgoing_energy_bitwise_identical": low.metadata["E_orb_final"] == high.metadata["E_orb_final"],
            "runs": []}
    for run in (low, high):
        m = run.metadata
        info["runs"].append({"samples": len(run.t), "nfev": m["nfev"],
                             "accepted_steps": m["accepted_steps"],
                             "termination": m["termination"],
                             "duration_seconds": m["duration_seconds"],
                             "pericenter_times": m["pericenter_times"],
                             "event_pericenter_over_Rstar": float(min(m["pericenter_radii_rsun"])/star.radius),
                             "minimum_sampled_separation_over_Rstar": float(m["minimum_sampled_separation_rsun"]/star.radius),
                             "sampled_max_surface_displacement": m["max_sampled_surface_displacement"],
                             "sampled_max_surface_upper_bound": m["max_surface_displacement_bound"],
                             "sampled_energy_error": m["max_abs_energy_error"],
                             "sampled_angular_momentum_error": m["relative_angular_momentum_error"],
                             "outgoing_orbital_energy": m["E_orb_final"]})
    info["saved_cases"] = {}
    for kind in ("binary", "capture"):
        m = json.loads((ROOT/"results"/f"{kind}.json").read_text())
        info["saved_cases"][kind] = {
            "minimum_event_separation_over_Rstar": min(m["pericenter_radii_rsun"])/m["radii_rsun"][0],
            "minimum_sampled_separation_over_Rstar": m["minimum_sampled_separation_rsun"]/m["radii_rsun"][0]}
    Path(__file__).with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

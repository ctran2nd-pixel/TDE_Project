"""Independent spectrum and timescale audit of the saved example trajectories."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "binary_tides.py").exists() else HERE.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star, TIME_SI, ENERGY_SI


def main():
    result = {"method": "Saved Cartesian orbit interpolated with a cubic Hermite spline using both positions and velocities. Modal energies reconstructed directly from saved canonical u,p. Peaks are sampled-time peaks, not continuously optimized extrema.",
              "cases": {}}
    for case in ("binary", "capture"):
        source = ROOT / "results" / f"{case}.npz"
        meta_path = source.with_suffix(".json")
        meta = json.loads(meta_path.read_text())
        data = np.load(source)
        stars = tuple(Star.load(n) for n in meta["star_names"])
        calc = BinaryTideCalculator(*stars)
        t, y = data["t"], data["y"]
        orbit = CubicHermiteSpline(t, y[:3].T, y[3:6].T, axis=0)
        sampled_omega = np.linalg.norm(np.cross(y[:3].T, y[3:6].T), axis=1)/np.sum(y[:3]**2, axis=0)
        peri = []
        for tp, rp in zip(meta["pericenter_times"], meta["pericenter_radii_rsun"]):
            R, V = orbit(tp), orbit(tp, 1)
            angular_rate = np.linalg.norm(np.cross(R, V))/np.dot(R, R)
            tau = 1/angular_rate
            peri.append({"time_seconds": tp*TIME_SI,
                         "r_event_rsun": rp,
                         "r_interpolation_relative_error": float(np.linalg.norm(R)/rp-1),
                         "omega_orbit_per_code_time": float(angular_rate),
                         "omega_orbit_per_second": float(angular_rate/TIME_SI),
                         "two_omega_orbit_period_seconds": float(np.pi/angular_rate*TIME_SI),
                         "encounter_r_over_v_seconds": float(tau*TIME_SI),
                         "gravity_timescale_seconds": float(np.sqrt(rp**3/calc.total_mass)*TIME_SI),
                         "two_omega_over_mode_omega": [list(map(float,2*angular_rate/s.omega)) for s in stars],
                         "mode_omega_times_encounter_duration": [list(map(float,s.omega*tau)) for s in stars]})
        n = calc.n_coords
        u = y[6:6+n].reshape(calc.n_modes, 5, len(t))
        p = y[6+n:].reshape(calc.n_modes, 5, len(t))
        energies = 0.5*np.sum(p*p+(calc.omega[:,None,None]*u)**2, axis=1)
        spectrum = []
        reconstruction_error = []
        first = 0
        for a, star in enumerate(stars):
            es = energies[first:first+len(star.omega)]
            first += len(star.omega)
            total = es.sum(axis=0)
            reconstruction_error.append(float(np.max(np.abs(total-data["diag_E_modes"][:,a]))))
            entries = []
            for k, order in enumerate(star.n_pg):
                entries.append({"n_pg": int(order),
                                "omega_code": float(star.omega[k]),
                                "frequency_hz": float(star.omega[k]/(2*np.pi*TIME_SI)),
                                "period_seconds": float(2*np.pi*TIME_SI/star.omega[k]),
                                "initial_energy_code": float(es[k,0]),
                                "final_energy_code": float(es[k,-1]),
                                "final_energy_joule": float(es[k,-1]*ENERGY_SI),
                                "final_fraction_of_star_mode_energy": float(es[k,-1]/total[-1]),
                                "sampled_peak_energy_code": float(es[k].max()),
                                "sampled_peak_fraction_of_peak_total": float(es[k].max()/total.max())})
            spectrum.append({"star": star.name, "modes": entries,
                             "f_final_energy_code": float(es[star.n_pg==0,-1].sum()),
                             "p_final_energy_code": float(es[star.n_pg>0,-1].sum()),
                             "p_final_energy_fraction": float(es[star.n_pg>0,-1].sum()/total[-1]),
                             "p_peak_sum_energy_code": float(es[star.n_pg>0].sum(axis=0).max()),
                             "p_peak_sum_fraction_of_peak_total": float(es[star.n_pg>0].sum(axis=0).max()/total.max())})
        result["cases"][case] = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                  "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                                  "saved_sample_interval_seconds": float(np.max(np.diff(t))*TIME_SI),
                                  "sampled_max_orbital_angular_rate_code": float(sampled_omega.max()),
                                  "sampled_max_two_omega_over_f_omega": [float(2*sampled_omega.max()/s.omega[s.n_pg==0][0]) for s in stars],
                                  "pericenters": peri,
                                  "spectrum": spectrum,
                                  "energy_reconstruction_max_absolute_errors": reconstruction_error}
    out = HERE / "37_frequency_timescales.json"
    out.write_text(json.dumps(result, indent=2)+"\n")
    for name, case in result["cases"].items():
        print(name, "pericenter Omega", [p["omega_orbit_per_code_time"] for p in case["pericenters"]])
        print("2Omega/f", [p["two_omega_over_mode_omega"][0][0] for p in case["pericenters"]])
        print("encounter seconds", [p["encounter_r_over_v_seconds"] for p in case["pericenters"]])
        print("p final fraction", case["spectrum"][0]["p_final_energy_fraction"])
        print("p peak fraction", case["spectrum"][0]["p_peak_sum_fraction_of_peak_total"])
        print("energies", [(m["n_pg"],m["period_seconds"],m["final_energy_code"],m["sampled_peak_energy_code"]) for m in case["spectrum"][0]["modes"]])


if __name__ == "__main__":
    main()

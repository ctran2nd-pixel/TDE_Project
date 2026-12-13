"""Independent analytic audit of saved point-mass integrations."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
REPORT = {}
for name in ("binary", "capture"):
    coupled = np.load(ROOT / "results" / f"{name}.npz")
    data = np.load(ROOT / "results" / f"{name}_point_mass.npz")
    meta = json.loads((ROOT / "results" / f"{name}_point_mass.json").read_text())
    cmeta = json.loads((ROOT / "results" / f"{name}.json").read_text())
    mass = np.asarray(meta["masses_msun"])
    total = mass.sum()
    mu = mass.prod() / total
    rvec, velocity = data["y"][:3].T, data["y"][3:6].T
    radius = np.linalg.norm(rvec, axis=1)
    energy = mu * np.sum(velocity**2, axis=1)/2 - mass.prod()/radius
    h = np.cross(rvec, velocity)
    evec = np.cross(velocity, h)/total - rvec/radius[:, None]
    ecc = np.linalg.norm(evec, axis=1)
    semimajor = -mass.prod()/(2*energy[0])
    rp = np.dot(h[0], h[0])/(total*(1+ecc[0]))
    expected_r = np.dot(h[0], h[0])/total/(1 + (rvec/radius[:, None])@evec[0])
    record = {
        "control_modes_none": meta["mode_orders"] == [[], []],
        "control_state_dimension": data["y"].shape[0],
        "initial_orbit_difference": float(np.max(abs(data["y"][:6,0]-coupled["y"][:6,0]))),
        "initial_orbital_energy": float(energy[0]),
        "final_orbital_energy": float(energy[-1]),
        "recomputed_max_abs_energy_drift": float(np.max(abs(energy-energy[0]))),
        "recomputed_relative_h_drift": float(np.max(np.linalg.norm(h-h[0], axis=1))/np.linalg.norm(h[0])),
        "initial_eccentricity": float(ecc[0]),
        "max_abs_evec_drift": float(np.max(np.linalg.norm(evec-evec[0], axis=1))),
        "max_conic_radius_residual_rsun": float(np.max(abs(radius-expected_r))),
        "predicted_pericenter_rsun": float(rp),
        "max_event_pericenter_error_rsun": float(np.max(abs(np.asarray(meta["pericenter_radii_rsun"])-rp))),
        "control_internal_and_interaction_energies_zero": bool(np.all(data["diag_E_modes"] == 0) and np.all(data["diag_E_interaction"] == 0)),
        "control_quadrupoles_zero": bool(np.all(data["diag_quadrupoles"] == 0)),
        "control_duration_seconds": meta["duration_seconds"],
        "coupled_duration_seconds": cmeta["duration_seconds"],
        "control_timestep_seconds": float((data["t"][1]-data["t"][0])*meta["time_unit_seconds"]),
        "coupled_timestep_seconds": float((coupled["t"][1]-coupled["t"][0])*meta["time_unit_seconds"]),
    }
    if name == "binary":
        period = 2*np.pi*np.sqrt(semimajor**3/total)
        times = np.asarray(meta["pericenter_times"])
        predicted_times = period*(.5 + np.arange(len(times)))
        mean = np.pi + 2*np.pi*data["t"]/period
        anomaly = mean.copy()
        for _ in range(12):
            anomaly -= (anomaly-ecc[0]*np.sin(anomaly)-mean)/(1-ecc[0]*np.cos(anomaly))
        analytic = np.column_stack((semimajor*(ecc[0]-np.cos(anomaly)),
                                    -semimajor*np.sqrt(1-ecc[0]**2)*np.sin(anomaly),
                                    np.zeros(len(anomaly))))
        record.update({"predicted_period_seconds": float(period*meta["time_unit_seconds"]),
                       "max_event_time_error_seconds": float(np.max(abs(times-predicted_times))*meta["time_unit_seconds"]),
                       "max_analytic_trajectory_error_rsun": float(np.max(np.linalg.norm(rvec-analytic,axis=1))),
                       "eight_orbit_final_position_error_rsun": float(np.linalg.norm(rvec[-1]-rvec[0])),
                       "all_energies_negative": bool(np.all(energy<0)),
                       "apsidal_angle_span_degrees": float(np.ptp(np.rad2deg(np.unwrap(meta["pericenter_angles"]))))})
    else:
        positive_a = -semimajor
        H = np.arccosh((radius[0]/positive_a+1)/ecc[0])
        first_peri = np.sqrt(positive_a**3/total)*(ecc[0]*np.sinh(H)-H)
        record.update({"all_energies_positive": bool(np.all(energy>0)),
                       "all_eccentricities_above_one": bool(np.all(ecc>1)),
                       "predicted_pericenter_seconds": float(first_peri*meta["time_unit_seconds"]),
                       "event_pericenter_time_error_seconds": float((meta["pericenter_times"][0]-first_peri)*meta["time_unit_seconds"]),
                       "predicted_in_out_duration_seconds": float(2*first_peri*meta["time_unit_seconds"]),
                       "duration_error_seconds": float(meta["duration_seconds"]-2*first_peri*meta["time_unit_seconds"]),
                       "initial_final_radius_difference_rsun": float(radius[-1]-radius[0]),
                       "final_radial_velocity": float(np.dot(rvec[-1],velocity[-1])/radius[-1])})
    REPORT[name] = record
output = Path(__file__).with_suffix(".json")
output.write_text(json.dumps(REPORT, indent=2)+"\n")
print(json.dumps(REPORT, indent=2))

"""Compare physically different stellar preparation at the same binary R,V."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star, TIME_SI

s = Star.load("MAMS0p15Msun", modes="all")
calc = BinaryTideCalculator(s, s)
a, e = 6*s.radius, 0.4
period = 2*np.pi*np.sqrt(a**3/calc.total_mass)
tdyn = np.sqrt(s.radius**3/s.mass)
energy_unit = s.mass**2/s.radius
summary = {
    "star": s.name, "mode_orders": s.n_pg.tolist(),
    "a_over_Rstar": 6, "eccentricity_initial": e,
    "period_seconds": period*TIME_SI,
    "duration_initial_Kepler_periods": 2,
    "energy_unit_GMstar2_over_Rstar": energy_unit,
    "preparations": {},
}
states = {}
sims = {}
for preparation in ("zero", "adiabatic"):
    y0 = calc.eccentric_initial_state(a, e, preparation)
    states[preparation] = y0
    sim = calc.run(y0, 2*period, samples=4001, rtol=1e-10, atol=2e-13,
                   max_step=.12*tdyn, label=f"initial_preparation_{preparation}")
    sims[preparation] = sim
    d = sim.diagnostics
    energies = d["E_modes"].sum(axis=1)
    summary["preparations"][preparation] = {
        "initial_Eorb": float(d["E_orb"][0]),
        "initial_Emodes": float(energies[0]),
        "initial_Einteraction": float(d["E_interaction"][0]),
        "initial_H": float(d["E_total"][0]),
        "initial_Jz": float(d["J_total"][0, 2]),
        "peak_Emodes": float(energies.max()),
        "peak_Emodes_over_GMstar2_Rstar": float(energies.max()/energy_unit),
        "final_Emodes": float(energies[-1]),
        "final_Emodes_over_GMstar2_Rstar": float(energies[-1]/energy_unit),
        "final_Eorb": float(d["E_orb"][-1]),
        "pericenter_times_over_initial_period": (np.array(sim.metadata["pericenter_times"])/period).tolist(),
        "pericenter_radii_over_Rstar": (np.array(sim.metadata["pericenter_radii_rsun"])/s.radius).tolist(),
        "pericenter_angles_rad": sim.metadata["pericenter_angles"],
        "max_abs_energy_error": sim.metadata["max_abs_energy_error"],
        "energy_error_over_exchange_scale": sim.metadata["energy_error_over_exchange_scale"],
        "relative_angular_momentum_error": sim.metadata["relative_angular_momentum_error"],
        "termination": sim.metadata["termination"],
    }

zero, ad = sims["zero"], sims["adiabatic"]
summary["comparison"] = {
    "initial_RV_max_absolute_difference": float(np.max(np.abs(states["zero"][:6]-states["adiabatic"][:6]))),
    "initial_H_adiabatic_minus_zero": float(ad.diagnostics["E_total"][0]-zero.diagnostics["E_total"][0]),
    "initial_Jz_adiabatic_minus_zero": float(ad.diagnostics["J_total"][0, 2]-zero.diagnostics["J_total"][0, 2]),
    "max_abs_radius_difference_over_Rstar": float(np.max(np.abs(ad.diagnostics["separation"]-zero.diagnostics["separation"]))/s.radius),
    "max_abs_Emodes_difference": float(np.max(np.abs(ad.diagnostics["E_modes"].sum(axis=1)-zero.diagnostics["E_modes"].sum(axis=1)))),
}

# Measure the initial adiabatic kinetic energy separately to make the H shift explicit.
_, _, u, p = calc.unpack(states["adiabatic"])
summary["adiabatic_initial_mode_kinetic_energy"] = float(.5*np.sum(p*p))
summary["adiabatic_initial_mode_elastic_energy"] = float(.5*np.sum(calc.omega[:, None]**2*u*u))

out = Path(__file__).with_suffix(".json")
out.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))

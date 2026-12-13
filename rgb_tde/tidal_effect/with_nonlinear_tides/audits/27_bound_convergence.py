"""Reproduce a two-orbit bound-binary numerical convergence audit."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import Star, BinaryTideCalculator


def main():
    star = Star.load("MAMS0p15Msun", modes="all")
    system = BinaryTideCalculator(star, star)
    tdyn = np.sqrt(star.radius**3/star.mass)
    a = 6*star.radius
    period = 2*np.pi*np.sqrt(a**3/system.total_mass)
    initial = system.eccentric_initial_state(a, .4)
    settings = {
        "baseline": dict(rtol=1e-10, atol=2e-13, max_step=.12*tdyn),
        "tight": dict(rtol=1e-12, atol=2e-15, max_step=.06*tdyn),
    }
    simulations = {}
    result = {"settings": settings, "period_code_units": float(period),
              "periods": 2, "mode_count": system.n_modes}
    for name, controls in settings.items():
        print("Running", name, flush=True)
        sim = system.run(initial, 2*period, samples=1601, **controls)
        simulations[name] = sim
        angle = np.unwrap(sim.metadata["pericenter_angles"])
        total = sim.diagnostics["E_total"]
        exchange = max(np.ptp(sim.diagnostics["E_orb"]),
                       np.ptp(sim.diagnostics["E_modes"].sum(axis=1)))
        result[name] = {
            "pericenter_times": sim.metadata["pericenter_times"],
            "pericenter_radii_rstar": (np.array(sim.metadata["pericenter_radii_rsun"])/star.radius).tolist(),
            "apsidal_advance_degrees": np.rad2deg(np.diff(angle)).tolist(),
            "max_abs_energy_error": float(np.max(np.abs(total-total[0]))),
            "max_energy_error_over_exchange": float(np.max(np.abs(total-total[0]))/exchange),
            "relative_angular_momentum_error": sim.metadata["relative_angular_momentum_error"],
            "nfev": sim.metadata["nfev"],
            "accepted_steps": sim.metadata["accepted_steps"],
            "E_orb_final": sim.metadata["E_orb_final"],
            "E_modes_final": sim.metadata["E_modes_final"],
            "runtime_seconds": sim.metadata["integration_seconds"],
        }
    b, t = simulations["baseline"], simulations["tight"]
    difference = b.y-t.y
    n = system.n_coords
    u_b, p_b = b.y[6:6+n], b.y[6+n:]
    u_t, p_t = t.y[6:6+n], t.y[6+n:]
    omega5 = np.repeat(system.omega, 5)[:, None]
    canonical_error = np.sqrt(np.sum((p_b-p_t)**2+omega5**2*(u_b-u_t)**2, axis=0))
    canonical_peak = np.max(np.sqrt(np.sum(p_t**2+omega5**2*u_t**2, axis=0)))
    result["differences"] = {
        "max_pericenter_time_over_period": float(np.max(np.abs(np.array(b.metadata["pericenter_times"])-np.array(t.metadata["pericenter_times"]))/period)),
        "max_pericenter_radius_over_rstar": float(np.max(np.abs(np.array(b.metadata["pericenter_radii_rsun"])-np.array(t.metadata["pericenter_radii_rsun"]))/star.radius)),
        "apsidal_advance_degrees": (np.array(result["baseline"]["apsidal_advance_degrees"])-np.array(result["tight"]["apsidal_advance_degrees"])).tolist(),
        "max_position_error_over_rstar": float(np.max(np.linalg.norm(difference[:3], axis=0))/star.radius),
        "endpoint_position_error_over_rstar": float(np.linalg.norm(difference[:3,-1])/star.radius),
        "max_velocity_error_over_stellar_dynamical_speed": float(np.max(np.linalg.norm(difference[3:6], axis=0))/np.sqrt(star.mass/star.radius)),
        "endpoint_velocity_error_over_stellar_dynamical_speed": float(np.linalg.norm(difference[3:6,-1])/np.sqrt(star.mass/star.radius)),
        "max_mode_u_error_over_peak": float(np.max(np.abs(u_b-u_t))/np.max(np.abs(u_t))),
        "max_mode_p_error_over_peak": float(np.max(np.abs(p_b-p_t))/np.max(np.abs(p_t))),
        "max_energy_weighted_mode_state_error_over_peak": float(np.max(canonical_error)/canonical_peak),
        "endpoint_energy_weighted_mode_state_error_over_peak": float(canonical_error[-1]/canonical_peak),
        "endpoint_orbital_energy_relative_difference": float(abs(b.diagnostics["E_orb"][-1]-t.diagnostics["E_orb"][-1])/abs(t.diagnostics["E_orb"][-1])),
        "endpoint_mode_energy_relative_difference": float(abs(b.diagnostics["E_modes"][-1].sum()-t.diagnostics["E_modes"][-1].sum())/t.diagnostics["E_modes"][-1].sum()),
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

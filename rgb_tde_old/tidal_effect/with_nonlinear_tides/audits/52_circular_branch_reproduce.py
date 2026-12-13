"""Focused edge audit of the circular initializer. Run from any directory."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star


def attempt(system, separation):
    try:
        y, omega = system.circular_initial_state(separation)
        return {"accepted": True, "omega": float(omega),
                "finite": bool(np.all(np.isfinite(y)))}
    except ValueError as exc:
        return {"accepted": False, "error": str(exc)}


star = Star.load(modes="f")
system = BinaryTideCalculator(star, star)
out = {"wide_endpoint": attempt(system, 1e5)}

# Decoupled coordinates cannot introduce a physical forcing resonance.
separation = 4 * star.radius
kepler = np.sqrt(2 * star.mass / separation**3)
uncoupled = replace(star, omega=np.array([kepler]), D=np.zeros(1))
out["zero_overlap_low_mode"] = attempt(BinaryTideCalculator(uncoupled, uncoupled), separation)
out["zero_overlap_low_mode"]["exact_pointmass_omega"] = float(kepler)

# Synthetic, otherwise valid oscillator: poles at x=Omega/Omega_K=1/sqrt(.81).
# Choose dimensionless response strength so the residual is positive in the
# bracket interior but negative at both endpoints.
alpha = .81
omega = 2 * kepler / np.sqrt(alpha)
candidate = replace(star, omega=np.array([omega]))
candidate_system = BinaryTideCalculator(candidate, candidate)
coefficient = (9 / (8 * candidate_system.mu * separation**8)
               * np.sum(candidate_system.companion_mass**2 * candidate_system.c**2)
               / (omega**2 * kepler**2))

for epsilon, label in [(.002, "missed_two_roots"), (.02, "genuine_no_root")]:
    altered = replace(candidate, D=candidate.D * np.sqrt(epsilon / coefficient))
    altered_system = BinaryTideCalculator(altered, altered)
    residual = lambda x: x*x - 1 - epsilon * (1 + 3/(1 - alpha*x*x))
    peak = minimize_scalar(lambda x: -residual(x), bounds=(1, 1/np.sqrt(alpha)-1e-8),
                           method="bounded", options={"xatol": 1e-14})
    item = attempt(altered_system, separation)
    item.update({"epsilon": epsilon, "x_resonance": float(1/np.sqrt(alpha)),
                 "residual_x1": float(residual(1)), "residual_x1p04": float(residual(1.04)),
                 "residual_x1p1": float(residual(1.1)),
                 "x_peak": float(peak.x), "residual_peak": float(residual(peak.x))})
    if residual(peak.x) > 0:
        item["root_ratios"] = [float(brentq(residual, 1, peak.x)),
                                float(brentq(residual, peak.x, 1/np.sqrt(alpha)-1e-8))]
    out[label] = item

# The fixed .499 omega margin itself excludes an admissible small-amplitude
# root when a coupled resonance lies only 0.05 percent above Omega_K.
near_alpha = 1 / 1.0005**2
near_omega = 2 * kepler / np.sqrt(near_alpha)
near = replace(star, omega=np.array([near_omega]))
near_system = BinaryTideCalculator(near, near)
near_coefficient = (9 / (8 * near_system.mu * separation**8)
                    * np.sum(near_system.companion_mass**2 * near_system.c**2)
                    / (near_omega**2 * kepler**2))
near = replace(near, D=near.D * np.sqrt(1e-9 / near_coefficient))
near_residual = lambda x: x*x - 1 - 1e-9 * (1 + 3/(1-near_alpha*x*x))
out["near_resonance_margin"] = attempt(BinaryTideCalculator(near, near), separation)
out["near_resonance_margin"].update({
    "x_resonance": 1.0005,
    "x_algorithm_upper": float(.499*near_omega/kepler),
    "low_root_ratio": float(brentq(near_residual, 1, 1.00001))
})

# A point-mass circle is enough to test the definition of the event.
point = BinaryTideCalculator(Star.load(modes="none"), Star.load(modes="none"))
y0, omega = point.circular_initial_state(separation)
period = 2*np.pi/omega
result = point.run(y0, period, samples=101, rtol=1e-11, atol=1e-13, max_step=period/50)
out["circular_events"] = {
    "pericenter_count": len(result.metadata["pericenter_times"]),
    "pericenter_times_over_period": (np.asarray(result.metadata["pericenter_times"])/period).tolist(),
    "relative_radius_range": float(np.ptp(result.diagnostics["separation"])/separation),
    "max_abs_radial_velocity": float(np.max(np.abs(np.sum(result.y[:3]*result.y[3:6], axis=0)
                                                            / result.diagnostics["separation"])))
}
path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
print(json.dumps(out, indent=2))

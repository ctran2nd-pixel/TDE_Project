"""Independent static-tide orbit using the final dynamical run's initial orbit."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import Star, TIME_SI


def main():
    metadata = json.loads((ROOT / "results/capture.json").read_text())
    with np.load(ROOT / "results/capture.npz") as data:
        y0 = data["y"][:6, 0].copy()
    stars = [Star.load(name) for name in metadata["star_names"]]
    m1, m2 = [s.mass for s in stars]
    mu = m1 * m2 / (m1 + m2)
    C = 1.5 * (m2**2 * stars[0].lambda_static
               + m1**2 * stars[1].lambda_static)
    r0 = np.linalg.norm(y0[:3])
    tdyn = np.sqrt(stars[0].radius**3 / m1)

    def rhs(t, y):
        R, V = y[:3], y[3:]
        r = np.linalg.norm(R)
        n = R/r
        a = -(m1+m2)*n/r**2 - 6*C*n/(mu*r**7)
        return np.concatenate((V, a))

    def outbound(t, y):
        return np.linalg.norm(y[:3])-r0
    outbound.terminal = True
    outbound.direction = 1

    def pericenter(t, y):
        return np.dot(y[:3], y[3:])/np.linalg.norm(y[:3])
    pericenter.direction = 1

    sol = solve_ivp(rhs, [0, 2*metadata["duration_seconds"]/TIME_SI], y0,
                    method="DOP853", rtol=1e-12, atol=1e-15,
                    max_step=0.2*tdyn, events=[outbound, pericenter],
                    dense_output=True)
    if sol.status != 1 or len(sol.t_events[1]) != 1:
        raise RuntimeError("Static-tide comparison did not complete a flyby")
    y = sol.sol(np.linspace(0, sol.t[-1], 4001))
    r = np.linalg.norm(y[:3], axis=0)
    Eorb = 0.5*mu*np.sum(y[3:]**2, axis=0)-m1*m2/r
    Ustatic = -C/r**6
    H = Eorb + Ustatic
    J = mu*np.cross(y[:3].T, y[3:].T)
    rperi = np.linalg.norm(sol.y_events[1][0, :3])
    scale = m1**2/stars[0].radius
    result = {
        "model": "Instantaneous static equilibrium tide with internal kinetic energy omitted",
        "initial_orbit": "Exactly the position and velocity of results/capture.npz",
        "lambda_static": [s.lambda_static for s in stars],
        "C_in_minus_C_over_R6": C,
        "initial_total_static_energy": float(H[0]),
        "initial_static_potential": float(Ustatic[0]),
        "initial_and_outgoing_radius_over_Rstar": float(r0/stars[0].radius),
        "static_minimum_radius_over_Rstar": float(rperi/stars[0].radius),
        "dynamic_minimum_radius_over_Rstar": metadata["pericenter_radii_rsun"][0]/stars[0].radius,
        "static_duration_seconds": float(sol.t[-1]*TIME_SI),
        "dynamic_duration_seconds": metadata["duration_seconds"],
        "static_Eorb_initial": float(Eorb[0]),
        "static_Eorb_outgoing": float(Eorb[-1]),
        "static_Eorb_change_at_same_radius": float(Eorb[-1]-Eorb[0]),
        "static_Eorb_initial_in_stellar_units": float(Eorb[0]/scale),
        "static_Eorb_outgoing_in_stellar_units": float(Eorb[-1]/scale),
        "dynamic_Eorb_initial_in_stellar_units": metadata["E_orb_initial_in_stellar_units"],
        "dynamic_Eorb_outgoing_in_stellar_units": metadata["E_orb_final_in_stellar_units"],
        "static_maximum_absolute_H_error": float(np.max(np.abs(H-H[0]))),
        "static_relative_J_error": float(np.max(np.linalg.norm(J-J[0], axis=1))/np.linalg.norm(J[0])),
        "static_first_pass_capture": bool(Eorb[-1] < 0),
        "dynamic_first_pass_capture": metadata["first_pass_capture"],
        "dynamic_permanent_capture_established": metadata["permanent_capture_established"],
    }
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

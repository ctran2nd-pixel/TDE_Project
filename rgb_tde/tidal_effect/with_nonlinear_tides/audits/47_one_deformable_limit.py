"""Focused one-deformable-star checks. Run from any working directory."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.integrate import quad, solve_ivp

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import Star, BinaryTideCalculator, BASIS


def main():
    star = Star.load(modes="f")
    point = Star.load(modes="none")
    one = BinaryTideCalculator(star, point)
    two = BinaryTideCalculator(star, star)
    swapped = BinaryTideCalculator(point, star)
    tdyn = np.sqrt(star.radius**3/star.mass)
    rp, start, vinf = 4*star.radius, 20*star.radius, .08*np.sqrt(star.mass/star.radius)
    end = 3*np.sqrt(start**3/one.total_mass)
    settings = dict(samples=1001, rtol=2e-11, atol=2e-14,
                    max_step=.3*tdyn, outbound_radius=start)
    results = {}
    simulations = {}
    for label, calc in (("one_deformable", one), ("both_deformable", two),
                        ("swapped_one_deformable", swapped)):
        sim = calc.run(calc.encounter_initial_state(rp, vinf, start), end,
                       label=label, **settings)
        simulations[label] = sim
        d = sim.diagnostics
        p1 = calc.mass[1]/calc.total_mass*sim.y[:3].T
        p2 = -calc.mass[0]/calc.total_mass*sim.y[:3].T
        v1 = calc.mass[1]/calc.total_mass*sim.y[3:6].T
        v2 = -calc.mass[0]/calc.total_mass*sim.y[3:6].T
        results[label] = {
            "n_modes": calc.n_modes, "state_dimension": calc.size,
            "termination": sim.metadata["termination"],
            "energy_error": sim.metadata["max_abs_energy_error"],
            "energy_error_over_exchange": sim.metadata["energy_error_over_exchange_scale"],
            "angular_momentum_relative_error": sim.metadata["relative_angular_momentum_error"],
            "Eorb_initial": float(d["E_orb"][0]), "Eorb_final": float(d["E_orb"][-1]),
            "mode_energy_final": d["E_modes"][-1].tolist(),
            "interaction_energy_final": float(d["E_interaction"][-1]),
            "quadrupole_max_norm_each_star": np.linalg.norm(d["quadrupoles"],axis=(2,3)).max(axis=0).tolist(),
            "surface_sampled_max": d["surface_displacement_sampled"].max(axis=0).tolist(),
            "surface_upper_max": d["surface_displacement_upper_bound"].max(axis=0).tolist(),
            "rms_displacement_max": d["rms_displacement_fraction"].max(axis=0).tolist(),
            "COM_residual": float(np.max(np.abs(calc.mass[0]*p1+calc.mass[1]*p2))),
            "momentum_residual": float(np.max(np.abs(calc.mass[0]*v1+calc.mass[1]*v2))),
        }
    a = simulations["one_deformable"]
    b = simulations["swapped_one_deformable"]
    results["swap_orbit_max_abs_difference"] = float(np.max(np.abs(a.y[:6]-b.y[:6])))
    results["swap_active_mode_max_abs_difference"] = float(np.max(np.abs(a.y[6:]-b.y[6:])))
    results["both_to_one_final_mode_energy_ratio"] = float(
        simulations["both_deformable"].diagnostics["E_modes"][-1].sum()/a.diagnostics["E_modes"][-1].sum())

    # Independently form the single quadrupole and the gravitational force.
    companion = Star.load("MAMS0p3Msun", modes="none")
    unequal = BinaryTideCalculator(star, companion)
    R = star.radius*np.array([5., -2., 1.])
    u = np.array([[.001, -.0003, .0007, -.0004, .0009]])
    r, n = np.linalg.norm(R), R/np.linalg.norm(R)
    Q = star.coupling[0]*np.einsum("a,aij->ij", u[0], BASIS)
    force = 3*companion.mass/r**4*(Q@n-2.5*(n@Q@n)*n)
    computed_tide = unequal.acceleration(R,u)+unequal.total_mass*n/r**2
    results["unequal_mass_direct_tidal_force_relative_error"] = float(
        np.linalg.norm(unequal.mu*computed_tide-force)/np.linalg.norm(force))
    equal_one = one.acceleration(R,u)+one.total_mass*n/r**2
    equal_two = two.acceleration(R,np.vstack([u,u]))+two.total_mass*n/r**2
    results["identical_quadrupoles_twice_force_relative_error"] = float(
        np.linalg.norm(equal_two-2*equal_one)/np.linalg.norm(equal_two))

    # A fixed STF component driven by an arbitrary smooth external field.
    # The legacy Gret_Q kernel has exactly the same physical coefficient.
    omega, c = star.omega[0], star.coupling[0]
    coef_legacy = 16*np.pi/15*star.mass*star.radius**2*star.D[0]**2/star.N[0]
    duration = 5/omega
    def field(t):
        return .003*np.cos(.7*omega*t)+.002*np.sin(1.3*omega*t)
    ode = solve_ivp(lambda t,z: [z[1],-omega**2*z[0]-.5*c*field(t)],
                    [0,duration],[0,0], method="DOP853",rtol=1e-12,atol=1e-16)
    Q_ode = c*ode.y[0,-1]
    Q_green = -coef_legacy*quad(lambda t: np.sin(omega*(duration-t))/omega*field(t),
                              0,duration,epsabs=1e-16,epsrel=1e-13)[0]
    results["prescribed_field_Green_vs_ODE"] = {
        "coefficient_relative_difference": float(abs(coef_legacy-.5*c*c)/coef_legacy),
        "Q_ode": float(Q_ode), "Q_green": float(Q_green),
        "relative_difference": float(abs(Q_ode-Q_green)/abs(Q_green)),
    }
    assert results["one_deformable"]["quadrupole_max_norm_each_star"][1] == 0
    for key in ("mode_energy_final", "surface_sampled_max", "surface_upper_max", "rms_displacement_max"):
        assert results["one_deformable"][key][1] == 0
    assert results["swap_orbit_max_abs_difference"] == 0
    assert results["unequal_mass_direct_tidal_force_relative_error"] < 1e-9
    assert results["prescribed_field_Green_vs_ODE"]["relative_difference"] < 1e-9
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()

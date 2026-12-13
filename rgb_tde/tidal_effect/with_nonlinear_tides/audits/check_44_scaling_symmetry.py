"""Independent Newtonian homology check, not a stellar evolution prescription."""
from pathlib import Path
import sys
import json
from dataclasses import replace
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import Star, BinaryTideCalculator


def relative_max(actual, expected):
    return float(np.max(np.abs(actual-expected)) / max(float(np.max(np.abs(expected))), 1e-300))


def main():
    # A simultaneous nontrivial mass and length transformation tests both exponents.
    a, b = 3.7, 1.6
    tau = np.sqrt(b**3/a)
    base_stars = (Star.load("MAMS0p15Msun"), Star.load("MAMS0p3Msun"))
    scaled_stars = tuple(replace(s, name=s.name+"_homology",
                                mass=a*s.mass, radius=b*s.radius,
                                omega=s.omega/tau, rho=(a/b**3)*s.rho)
                         for s in base_stars)
    base = BinaryTideCalculator(*base_stars)
    scaled = BinaryTideCalculator(*scaled_stars)
    scale = np.concatenate((np.full(3,b), np.full(3,b/tau),
                            np.full(base.n_coords,np.sqrt(a)*b),
                            np.full(base.n_coords,a/np.sqrt(b))))
    n = np.array([1., 2., -1.])/np.sqrt(6.)
    tangential = np.cross(n, np.array([-.3, .4, .8]))
    tangential /= np.linalg.norm(tangential)
    radius = 5*sum(s.radius for s in base_stars)
    y0 = base.initial_state(radius*n, .9*np.sqrt(base.total_mass/radius)*tangential,
                            "adiabatic")
    # Free excitation makes all five STF components and momentum blocks nonzero.
    rng = np.random.default_rng(44064)
    _, _, u, p = base.unpack(y0)
    for A, s in enumerate(base_stars):
        mask = base.owner == A
        strength = 1e-4*np.sqrt(s.mass*s.radius**2)*s.omega.min()
        u[mask] += strength/s.omega[:,None]*rng.normal(size=(mask.sum(),5))
        p[mask] += strength*rng.normal(size=(mask.sum(),5))
    z0 = scale*y0
    expected_rhs = (scale/tau)*base.rhs(0,y0)
    actual_rhs = scaled.rhs(0,z0)
    block_slices = {"position":slice(0,3), "velocity":slice(3,6),
                    "u":slice(6,6+base.n_coords), "p":slice(6+base.n_coords,None)}
    rhs_errors = {k:relative_max(actual_rhs[v], expected_rhs[v])
                  for k,v in block_slices.items()}
    # Max step is tied to the fastest mode, then transformed with physical time.
    t_end = .3*2*np.pi*np.sqrt(radius**3/base.total_mass)
    max_step = .25/base.omega.max()
    run0 = base.run(y0,t_end,samples=257,rtol=2e-11,atol=2e-14,
                    max_step=max_step,label="homology_original")
    run1 = scaled.run(z0,tau*t_end,samples=257,rtol=2e-11,atol=2e-14,
                      max_step=tau*max_step,label="homology_scaled")
    expected_y = scale[:,None]*run0.y
    trajectory_errors = {k:relative_max(run1.y[v],expected_y[v])
                         for k,v in block_slices.items()}
    energy_scale = a*a/b
    angular_scale = a**1.5*np.sqrt(b)
    diagnostic_errors = {}
    for key in ("E_orb","E_modes","E_interaction","E_total"):
        diagnostic_errors[key] = relative_max(run1.diagnostics[key],energy_scale*run0.diagnostics[key])
    for key in ("J_orb","J_modes","J_total"):
        diagnostic_errors[key] = relative_max(run1.diagnostics[key],angular_scale*run0.diagnostics[key])
    for key in ("rms_displacement_fraction","surface_displacement_sampled",
                "surface_displacement_upper_bound","mode_binding_fraction","eccentricity"):
        diagnostic_errors[key] = relative_max(run1.diagnostics[key],run0.diagnostics[key])
    diagnostic_errors["quadrupoles"] = relative_max(run1.diagnostics["quadrupoles"],a*b*b*run0.diagnostics["quadrupoles"])
    diagnostic_errors["surface_enclosure_gap"] = relative_max(run1.diagnostics["surface_enclosure_gap"],b*run0.diagnostics["surface_enclosure_gap"])
    star_errors = {
        "rho": max(relative_max(z.rho,(a/b**3)*s.rho) for s,z in zip(base_stars,scaled_stars)),
        "coupling": max(relative_max(z.coupling,np.sqrt(a)*b*s.coupling) for s,z in zip(base_stars,scaled_stars)),
        "lambda_static": max(abs(z.lambda_static/(b**5*s.lambda_static)-1) for s,z in zip(base_stars,scaled_stars)),
        "k2": max(abs(z.k2/s.k2-1) for s,z in zip(base_stars,scaled_stars)),
        "binding_energy": max(abs(z.binding_energy/(energy_scale*s.binding_energy)-1) for s,z in zip(base_stars,scaled_stars))}
    result = {"mass_factor":a,"length_factor":b,"time_factor":tau,
              "mode_counts":[len(s.omega) for s in base_stars], "state_dimension":base.size,
              "rhs_relative_errors":rhs_errors,"trajectory_relative_errors":trajectory_errors,
              "diagnostic_relative_errors":diagnostic_errors,"star_property_relative_errors":star_errors,
              "base_energy_error_over_reference_scale":run0.metadata["energy_error_over_reference_scale"],
              "scaled_energy_error_over_reference_scale":run1.metadata["energy_error_over_reference_scale"],
              "duration_code":float(t_end),"accepted_steps":[run0.metadata["accepted_steps"],run1.metadata["accepted_steps"]],
              "interpretation":"Mathematical homology check with fixed dimensionless eigenfunctions, not a physical stellar mass-radius relation."}
    assert max(rhs_errors.values()) < 1e-13
    assert max(trajectory_errors.values()) < 1e-8
    assert max(diagnostic_errors.values()) < 1e-8
    assert max(star_errors.values()) < 1e-13
    path = Path(__file__).with_name("44_scaling_symmetry.json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

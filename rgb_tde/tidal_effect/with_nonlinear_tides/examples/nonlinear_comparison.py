"""Reproduce linear/nonlinear runs with identical initial states.

python -m examples.nonlinear_comparison --modes f --case all

The shipped coefficients use the explicitly recorded fixed-Gamma1 material
EOS completion. They are not a measurement of the nonlinear MESA EOS.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from binary_tides import Star, BinarySystem, NonlinearCouplings


def run(case="all", modes="f", output=None, periods=2.0, samples=801):
    root = Path(__file__).resolve().parents[1]
    output = Path(output) if output else root / "results/nonlinear"
    output.mkdir(parents=True, exist_ok=True)
    star = Star.load("MAMS0p15Msun", modes=modes)
    coefficient_path = root / "data/nonlinear" / f"{star.name}-{modes}-fixed-gamma.npz"
    couplings = NonlinearCouplings.load(coefficient_path, star)
    systems = {"linear": BinarySystem(star, star),
               "nonlinear": BinarySystem(star, star, nonlinear=(couplings, couplings))}
    dynamical_time = np.sqrt(star.radius**3 / star.mass)
    cases = ("binary", "encounter") if case == "all" else (case,)
    summary = {"star": star.name, "modes": modes, "coefficient_file": str(coefficient_path.relative_to(root)),
               "eos_provenance": json.loads(couplings.provenance),
               "initial_comparison": "Identical orbital and zero-mode initial states"}
    for name in cases:
        linear = systems["linear"]
        if name == "binary":
            a = 7 * star.radius
            initial = linear.eccentric_initial_state(a, 0.4, mode_initialization="zero")
            end = periods * 2 * np.pi * np.sqrt(a**3 / linear.total_mass)
        else:
            initial = linear.encounter_initial_state(4 * star.radius,
                        0.003 * np.sqrt(star.mass/star.radius), 25 * star.radius)
            # Fixed common time grid permits direct trajectory comparison.
            end = 2.1 * np.sqrt((25 * star.radius)**3 / linear.total_mass)
        results = {}
        for model, system in systems.items():
            result = system.run(initial.copy(), end, samples=samples,
                                rtol=2e-10, atol=2e-13, max_step=0.15*dynamical_time,
                                label=f"{name}_{model}_{modes}")
            if model == "nonlinear":
                from binary_tides.validity import deformation_metrics
                coordinates = result.y[system.u_slice].T.reshape(samples, system.n_modes, 5)
                chosen = np.unique(np.r_[np.linspace(0, samples-1, 25, dtype=int),
                    np.argmin(result.diagnostics["separation"])])
                metrics = deformation_metrics(star, coordinates[chosen, :len(star.omega)])
                result.metadata["max_material_strain_sampled"] = float(np.max(metrics["max_strain_sampled"]))
                result.metadata["minimum_material_jacobian_sampled"] = float(np.min(metrics["min_jacobian_sampled"]))
                result.metadata["validity_sampling_note"] = "Finite radial/angular sampling at 25 times and sampled pericenter, not a global bound."
            result.save(output / f"{name}_{model}_{modes}.npz")
            results[model] = result
        first, second = results["linear"], results["nonlinear"]
        if first.y.shape != second.y.shape or not np.array_equal(first.t, second.t):
            raise RuntimeError("Runs terminated at different times; compare event states explicitly")
        qscale = np.max(np.linalg.norm(first.diagnostics["quadrupoles"], axis=(-2,-1)))
        qdiff = np.max(np.linalg.norm(second.diagnostics["quadrupoles"]-first.diagnostics["quadrupoles"], axis=(-2,-1)))
        summary[name] = {model: result.metadata for model, result in results.items()}
        summary[name]["max_quadrupole_difference_over_peak_linear"] = float(qdiff/qscale)
        summary[name]["max_position_difference_over_Rstar"] = float(np.max(np.linalg.norm(second.y[:3]-first.y[:3], axis=0))/star.radius)
        print(name, "relative quadrupole change", qdiff/qscale,
              "energy drift", second.metadata["energy_error_over_reference_scale"], flush=True)
    (output / f"comparison-{modes}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", "binary", "encounter"], default="all")
    parser.add_argument("--modes", choices=["f", "all"], default="f")
    parser.add_argument("--periods", type=float, default=2.0)
    parser.add_argument("--samples", type=int, default=801)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()

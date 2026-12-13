"""Compare linear, cubic and quartic tides with identical initial states.

Run from the package root with ``python -m examples.quartic_comparison``.
The supplied quartic match contains one complete l=2 f-mode multiplet per
star and assumes a fixed-Gamma1 EOS for each material element.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from binary_tides import BinarySystem, NonlinearCouplings, Star
from binary_tides.validity import deformation_metrics


def _difference(reference, candidate, star):
    if not np.array_equal(reference.t, candidate.t):
        raise RuntimeError("The runs have different stopping times")
    q0 = reference.diagnostics["quadrupoles"]
    dq = candidate.diagnostics["quadrupoles"] - q0
    scale = np.max(np.linalg.norm(q0, axis=(-2, -1)))
    return {
        "max_quadrupole_difference_over_peak_reference": float(
            np.max(np.linalg.norm(dq, axis=(-2, -1))) / max(scale, 1e-30)),
        "max_position_difference_over_Rstar": float(
            np.max(np.linalg.norm(candidate.y[:3] - reference.y[:3], axis=0))
            / star.radius),
    }


def _strain(result, system, star):
    count = len(result.t)
    u = result.y[system.u_slice].T.reshape(count, system.n_modes, 5)
    selected = np.unique(np.r_[
        np.linspace(0, count - 1, 41, dtype=int),
        np.argmin(result.diagnostics["separation"]),
        np.argmax(np.linalg.norm(u[:, 0], axis=-1)),
    ])
    # Both stars are identical and have identical zero-mode initial data.
    metrics = deformation_metrics(star, u[selected, :len(star.omega)],
                                  radial_samples=128, angular_order=8)
    result.metadata["max_material_strain_sampled"] = float(
        np.max(metrics["max_strain_sampled"]))
    result.metadata["minimum_material_jacobian_sampled"] = float(
        np.min(metrics["min_jacobian_sampled"]))
    result.metadata["validity_sampling"] = {
        "times": int(len(selected)),
        "radial_points": int(metrics["radial_sample_count"]),
        "directions": int(metrics["angular_sample_count"]),
        "meaning": "Finite sampling of star 1, not a continuous global bound",
    }


def run(case="all", output=None, periods=2.0, samples=801,
        coefficients=None, refine=False):
    root = Path(__file__).resolve().parents[1]
    output = Path(output) if output else root / "results/quartic"
    output.mkdir(parents=True, exist_ok=True)
    path = Path(coefficients) if coefficients else (
        root / "data/nonlinear/MAMS0p15Msun-f-quartic-fixed-gamma.npz")
    star = Star.load("MAMS0p15Msun", modes="f")
    quartic = NonlinearCouplings.load(path, star)
    if not np.any(quartic.quartic):
        raise ValueError("Supply a matched archive containing nonzero quartic terms")
    cubic = NonlinearCouplings.from_star(
        star, quartic.kappa, quartic.beta,
        provenance="Same cubic and quadratic-quadrupole coefficients as the quartic run")
    systems = {
        "linear": BinarySystem(star, star),
        "cubic": BinarySystem(star, star, nonlinear=(cubic, cubic)),
        "quartic": BinarySystem(star, star, nonlinear=(quartic, quartic)),
    }
    dynamical_time = np.sqrt(star.radius**3 / star.mass)
    summary = {
        "star": star.name, "modes": "One complete l=2 f-mode multiplet per star",
        "coefficient_file": path.name,
        "coefficient_provenance": json.loads(quartic.provenance),
        "boundedness": quartic.boundedness_report(),
        "comparison": "Identical orbital and zero-mode initial states",
        "interpretation": "Restricted l=2 model with explicit material EOS closure",
    }
    cases = ("binary", "encounter") if case == "all" else (case,)
    for name in cases:
        linear = systems["linear"]
        if name == "binary":
            a = 7 * star.radius
            initial = linear.eccentric_initial_state(a, 0.4, mode_initialization="zero")
            end = periods * 2 * np.pi * np.sqrt(a**3 / linear.total_mass)
        else:
            initial = linear.encounter_initial_state(
                4 * star.radius, 0.003 * np.sqrt(star.mass / star.radius),
                25 * star.radius)
            end = 2.1 * np.sqrt((25 * star.radius)**3 / linear.total_mass)
        results = {}
        for model, system in systems.items():
            result = system.run(
                initial.copy(), end, samples=samples, rtol=2e-10, atol=2e-13,
                max_step=0.15 * dynamical_time, label=f"{name}_{model}_f")
            _strain(result, system, star)
            result.save(output / f"{name}_{model}_f.npz")
            results[model] = result
            print(name, model, "energy drift",
                  result.metadata["energy_error_over_reference_scale"], flush=True)
        summary[name] = {model: value.metadata for model, value in results.items()}
        summary[name]["cubic_vs_linear"] = _difference(
            results["linear"], results["cubic"], star)
        summary[name]["quartic_vs_cubic"] = _difference(
            results["cubic"], results["quartic"], star)
        if refine:
            refined = systems["quartic"].run(
                initial.copy(), end, samples=samples, rtol=2e-12, atol=2e-15,
                max_step=0.075 * dynamical_time, label=f"{name}_quartic_refined_f")
            refined.save(output / f"{name}_quartic_refined_f.npz")
            summary[name]["quartic_numerical_refinement"] = {
                **_difference(results["quartic"], refined, star),
                "metadata": refined.metadata,
            }
    with (output / "comparison-f.json").open("w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", "binary", "encounter"], default="all")
    parser.add_argument("--periods", type=float, default=2.0)
    parser.add_argument("--samples", type=int, default=801)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coefficients", type=Path)
    parser.add_argument("--refine", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

"""Reproduce fixed-radius free-mode phase bounds for the capture endpoint."""
from pathlib import Path
import json
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1]
PACKAGE = BASE if (BASE / "binary_tides.py").is_file() else BASE / "PerTDE-binary"
sys.path.insert(0, str(PACKAGE))
from binary_tides import BinaryTideCalculator, Star


def main():
    meta = json.loads((PACKAGE / "results/capture.json").read_text())
    stars = tuple(Star.load(name) for name in meta["star_names"])
    system = BinaryTideCalculator(*stars)
    with np.load(PACKAGE / "results/capture.npz") as data:
        R, V, u, p = system.unpack(data["y"][:, -1])
        Eorb = float(data["diag_E_orb"][-1])
        Eint = float(data["diag_E_interaction"][-1])
    radius = np.linalg.norm(R)
    fields = system.tidal_components(R)
    Ecoord = .5 * (p**2 + system.omega[:, None]**2 * u**2)
    En = Ecoord.sum(axis=1)
    Ea = np.array([En[system.owner == a].sum() for a in (0, 1)])
    c = system.c
    w = system.omega
    fieldnorm = np.linalg.norm(fields, axis=1)
    lams = np.array([s.lambda_static for s in stars])
    # Largest bound allows all energy to be redistributed between every mode.
    bound_total = np.sqrt(En.sum() * np.sum(lams * fieldnorm**2))
    # Successively retain each star, radial-mode, and STF-component energy.
    bound_star = np.sum(np.sqrt(Ea*lams)*fieldnorm)
    bound_mode = np.sum(c/w * np.sqrt(En/2) * fieldnorm[system.owner])
    bound_component = np.sum(c[:, None]/w[:, None] * np.sqrt(Ecoord/2)
                             * np.abs(fields[system.owner]))
    reconstructed = .5*np.sum(c[:, None]*u*fields[system.owner])
    analytic_total = np.sqrt(6*En.sum()*np.sum(lams*system.mass[::-1]**2))/radius**3
    numerical_buffer = 10*meta["max_abs_energy_error"]
    # Fixed total H and free-oscillator energy: Eorb_new=Eorb+Eint-Eint_new.
    maximum_orbital_energy = Eorb + Eint + bound_total + numerical_buffer
    result = {
        "radius_over_Rstar1": float(radius/stars[0].radius),
        "E_orb": Eorb,
        "E_interaction": Eint,
        "E_modes": float(En.sum()),
        "phase_bound_total_energy_only": float(bound_total),
        "phase_bound_each_star_energy": float(bound_star),
        "phase_bound_each_radial_mode_energy": float(bound_mode),
        "phase_bound_each_STF_component_energy": float(bound_component),
        "binding_over_total_phase_bound": float(-Eorb/bound_total),
        "actual_interaction_over_total_phase_bound": float(abs(Eint)/bound_total),
        "numerical_buffer": float(numerical_buffer),
        "maximum_E_orb_over_all_endpoint_phases_at_fixed_H_and_mode_energy": float(maximum_orbital_energy),
        "endpoint_label_robust_to_all_free_mode_phases": bool(maximum_orbital_energy < 0),
        "interaction_reconstruction_abs_error": float(abs(reconstructed-Eint)),
        "analytic_tensor_norm_bound_abs_error": float(abs(analytic_total-bound_total)),
        "scope": "Fixed outgoing radius and free-oscillator energy. Does not bound future mode-energy exchange or arbitrary incoming phases.",
    }
    assert abs(reconstructed-Eint) < 1e-20
    assert abs(analytic_total-bound_total) < 1e-20
    assert abs(Eint) <= bound_component <= bound_mode <= bound_star*(1+1e-14)
    assert bound_star <= bound_total*(1+1e-14)
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

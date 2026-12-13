"""Focused public-input probes, without changing production code."""
import dataclasses
import json
import pathlib
import sys
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star

star = Star.load()
empty = Star.load(modes="none")
records = {}


def probe(name, action):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = action()
        records[name] = {"status": "accepted", "result": result,
                         "warnings": [str(w.message) for w in caught]}
    except Exception as exc:
        records[name] = {"status": "rejected", "exception": type(exc).__name__,
                         "message": str(exc)}


for field in ("mass", "radius"):
    for value in (0.0, -1.0, np.nan, np.inf):
        probe(f"{field}_{value}", lambda f=field, v=value:
              BinaryTideCalculator(dataclasses.replace(star, **{f: v}), empty).size)
for field in ("omega", "N"):
    for value in (0.0, -1.0, np.nan, np.inf):
        values = getattr(star, field).copy()
        values[0] = value
        probe(f"{field}_{value}", lambda f=field, v=values:
              BinaryTideCalculator(dataclasses.replace(star, **{f: v}), empty).size)
for value in (np.nan, np.inf):
    values = star.D.copy()
    values[0] = value
    probe(f"D_{value}", lambda v=values:
          BinaryTideCalculator(dataclasses.replace(star, D=v), empty).size)


def malformed_star(field, values):
    model = BinaryTideCalculator(dataclasses.replace(star, **{field: values}), empty)
    y = model.initial_state([10*star.radius, 0, 0], [0, .1, 0])
    derivative = model.rhs(0, y)
    diag = model.diagnostics(np.array([0.0]), y[:, None])
    return {"state_size": model.size, "rhs_size": derivative.size,
            "coupling_relative_change": float(np.linalg.norm(model.c-star.coupling) /
                                                np.linalg.norm(star.coupling)),
            "finite_diagnostics": all(np.all(np.isfinite(v)) for v in diag.values())}


probe("singleton_D", lambda: malformed_star("D", star.D[:1]))
probe("singleton_N", lambda: malformed_star("N", star.N[:1]))
probe("singleton_mode_order", lambda: malformed_star("n_pg", star.n_pg[:1]))
probe("one_surface_eigenfunction", lambda: malformed_star("xi_r", star.xi_r[:1]))
probe("zero_binding_U", lambda: malformed_star("U", 0.0))
probe("zero_radial_columns", lambda: malformed_star("xi_r", star.xi_r[:, :0]))

calc = BinaryTideCalculator(empty, empty)
y = calc.eccentric_initial_state(6*star.radius, .4)
for name, kwargs in {
    "zero_duration": {"t_end": 0},
    "nan_duration": {"t_end": np.nan},
    "infinite_duration": {"t_end": np.inf},
    "one_sample": {"samples": 1},
    "noninteger_samples": {"samples": 2.2},
    "nan_rtol": {"rtol": np.nan},
    "zero_atol": {"atol": 0},
    "nan_max_step": {"max_step": np.nan},
    "negative_max_step": {"max_step": -1},
    "nan_outbound": {"outbound_radius": np.nan},
    "inside_outbound": {"outbound_radius": star.radius},
}.items():
    options = {"t_end": .01, "samples": 3}
    options.update(kwargs)
    probe(name, lambda kw=options: calc.run(y, **kw).metadata["termination"])

probe("empty_modes_zero", lambda: calc.run(y, .01, samples=3).metadata["termination"])
probe("empty_modes_adiabatic", lambda: calc.initial_state(
    [5*star.radius, 0, 0], [0, .1, 0], "adiabatic").tolist())
probe("empty_modes_circular", lambda: float(calc.circular_initial_state(5*star.radius)[1]))


def contact_crossing():
    incoming = calc.initial_state([3*star.radius, 0, 0], [-1, 0, 0])
    result = calc.run(incoming, 2, samples=7, max_step=.01)
    return {"termination": result.metadata["termination"],
            "final_radius_over_contact": float(np.linalg.norm(result.y[:3, -1]) /
                                                 calc.contact_radius)}


probe("radial_contact_crossing", contact_crossing)
probe("initial_touch", lambda: calc.initial_state([calc.contact_radius, 0, 0], [0, .1, 0]).tolist())
probe("nonfinite_initial_velocity", lambda: calc.initial_state([5*star.radius, 0, 0], [np.inf, 0, 0]).tolist())
probe("scalar_initial_position", lambda: calc.initial_state(5*star.radius, [0, .1, 0]).tolist())
probe("singleton_initial_velocity", lambda: calc.initial_state([5*star.radius, 0, 0], [.1]).tolist())
probe("overcontact_eccentric_pericenter", lambda: calc.eccentric_initial_state(
    3*star.radius, .8).tolist())
probe("encounter_inside_contact", lambda: calc.encounter_initial_state(
    star.radius, .01, 30*star.radius).tolist())
probe("encounter_start_inside_rp", lambda: calc.encounter_initial_state(
    3*star.radius, .01, 2.5*star.radius).tolist())
probe("negative_vinfinity", lambda: calc.encounter_initial_state(
    3*star.radius, -.01, 30*star.radius).tolist())
probe("circular_contact", lambda: calc.circular_initial_state(calc.contact_radius))

output = pathlib.Path(__file__).with_suffix(".json")
output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
print(json.dumps(records, indent=2, allow_nan=False))

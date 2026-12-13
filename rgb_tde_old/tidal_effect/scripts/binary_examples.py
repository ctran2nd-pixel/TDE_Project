#!/usr/bin/env python3
r"""Run the two worked examples, each with its point-mass control.

``binary``: two stars on an eccentric bound orbit (apocentre start, adiabatic
modes), the apsidal advance the tides cause. ``capture``: a first close
encounter of unexcited stars, classified at the outbound radius. The recipe
is :func:`bintides.scan.simulate`; flags, defaults and metadata keys are those
of the original ``run_examples.py`` (all radii in units of star 1's radius).

Each case writes ``<case>.npz/.json`` and ``<case>_point_mass.npz/.json``
through :mod:`bintides.io` and merges its metadata into ``summary.json``; a
single-case run keeps the other case's entry. ``scripts/binary_figures.py``
redraws everything from these files.

Examples
--------
::

    python scripts/binary_examples.py
    python scripts/binary_examples.py --case capture --vinf-kms 12 --rp-rstar 3.5
    python scripts/binary_examples.py --case binary --star2 MAMS0p3Msun --a-rstar 12 \
        --eccentricity 0.2 --periods 2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bintides.capture import classify  # noqa: E402
from bintides.diagnostics import energies, run_summary  # noqa: E402
from bintides.initial import kepler_period  # noqa: E402
from bintides.io import save  # noqa: E402
from bintides.scan import ScanPoint, simulate  # noqa: E402

DEFAULT_OUTPUT = ROOT / "results" / "binary"

#: case -> (orbit, coupled label, control label); the labels and file stems of the original.
CASES = {"binary": ("bound", "bound_binary", "binary_point_mass"),
         "capture": ("encounter", "tidal_capture", "capture_point_mass")}

#: Output samples of the point-mass controls in the original examples.
CONTROL_SAMPLES = 2401


def run_case(point: ScanPoint, label: str, star_dir: str | None = None):
    """Integrate one run and assemble the original metadata dictionary.

    Returns ``(binary, traj, summary)``: :func:`bintides.diagnostics.run_summary`
    plus the example's input keys, plus the capture keys for an encounter.
    """
    binary, traj = simulate(point, star_dir, label=label)
    units = binary.units
    initial = traj.meta["initial"]
    summary = run_summary(binary, traj)
    if point.orbit == "bound":
        summary.update({
            "initial_a_over_Rstar1": point.a,
            "initial_osculating_e": point.e,
            "Kepler_period_seconds": float(units.to_cgs(kepler_period(binary, initial["a"]),
                                                        "time")),
            "mode_initialization": "instantaneous adiabatic q and qdot",
            "requested_Kepler_periods": point.periods,
            "orbital_energy_always_negative": bool(np.all(energies(binary, traj).E_orb < 0)),
        })
    else:
        summary.update({
            "nominal_rp_over_Rstar1": point.rp,
            "v_infinity_kms": float(units.velocity_to_kms(initial["v_inf"])),
            "start_and_outbound_radius_over_Rstar1": point.start,
            "mode_initialization": "zero modes and velocities at finite incoming separation",
            **classify(binary, traj).metadata(binary),
        })
    return binary, traj, summary


def parse_arguments(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["binary", "capture", "all"], default="all")
    ap.add_argument("--star1", default="MAMS0p15Msun")
    ap.add_argument("--star2", default="MAMS0p15Msun")
    ap.add_argument("--modes", choices=["all", "f", "g", "p", "none"], default="all")
    ap.add_argument("--a-rstar", type=float, default=6.0, help="semimajor axis / R1")
    ap.add_argument("--eccentricity", type=float, default=0.4)
    ap.add_argument("--periods", type=float, default=8.0, help="initial Kepler periods")
    ap.add_argument("--rp-rstar", type=float, default=3.0, help="point-mass pericentre / R1")
    ap.add_argument("--vinf-kms", type=float, default=None,
                    help="speed at infinity (default 0.02 sqrt(G M1/R1))")
    ap.add_argument("--start-rstar", type=float, default=60.0,
                    help="start and outbound radius / R1")
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--atol", type=float, default=2e-13)
    ap.add_argument("--max-step-dyn", type=float, default=0.12,
                    help="step cap in units of star 1's dynamical time")
    ap.add_argument("--samples", type=int, default=None,
                    help="output samples of the coupled run (default 4801 / 3601)")
    ap.add_argument("--star-dir", default=None,
                    help="GYRE models (default: repository current data; BINTIDES_STAR_DIR overrides)")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_arguments(argv)
    common = dict(star1=args.star1, star2=args.star2, modes=args.modes, rtol=args.rtol,
                  atol=args.atol, max_step_dyn=args.max_step_dyn, samples=args.samples)
    points = {
        "binary": ScanPoint(orbit="bound", a=args.a_rstar, e=args.eccentricity,
                            periods=args.periods, **common),
        "capture": ScanPoint(orbit="encounter", rp=args.rp_rstar, v_inf_kms=args.vinf_kms,
                             start=args.start_rstar, **common),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for case in (("binary", "capture") if args.case == "all" else (args.case,)):
        _, label, control_label = CASES[case]
        point = points[case]
        control = dataclasses.replace(point, modes="none", samples=CONTROL_SAMPLES)
        _, traj, meta = run_case(point, label, args.star_dir)
        _, control_traj, _ = run_case(control, control_label, args.star_dir)
        save(traj, args.output / case)
        save(control_traj, args.output / f"{case}_point_mass")
        summary[case] = meta
        print(case, json.dumps(meta, indent=2), flush=True)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

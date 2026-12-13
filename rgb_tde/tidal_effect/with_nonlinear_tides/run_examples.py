"""CLI for the two examples. Physics and run flow live in examples/.

python run_examples.py --case all
python run_examples.py --case capture --vinf-kms 12 --rp-rstar 3.5
"""

import argparse
import json
from pathlib import Path

from examples import bound_binary, tidal_capture


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["binary", "capture", "all"], default="all")
    parser.add_argument("--star1", default="MAMS0p15Msun")
    parser.add_argument("--star2", default="MAMS0p15Msun")
    parser.add_argument("--modes", choices=["all", "f", "g", "p", "none"], default="all")
    parser.add_argument("--a-rstar", type=float, default=6.0)
    parser.add_argument("--eccentricity", type=float, default=0.4)
    parser.add_argument("--periods", type=float, default=8.0)
    parser.add_argument("--rp-rstar", type=float, default=3.0)
    parser.add_argument("--vinf-kms", type=float, default=None)
    parser.add_argument("--start-rstar", type=float, default=60.0)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--atol", type=float, default=2e-13)
    parser.add_argument("--max-step-dyn", type=float, default=0.12)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--nonlinear-couplings1", type=Path,
                        help="Cubic or quartic canonical coupling archive for star 1")
    parser.add_argument("--nonlinear-couplings2", type=Path,
                        help="Cubic or quartic canonical coupling archive for star 2")
    args = parser.parse_args()
    if (args.nonlinear_couplings1 is None) != (args.nonlinear_couplings2 is None):
        parser.error("Supply nonlinear coupling archives for both stars")
    return args


def main():
    args = parse_arguments()
    common_options = {
        "star1": args.star1,
        "star2": args.star2,
        "modes": args.modes,
        "rtol": args.rtol,
        "atol": args.atol,
        "max_step_dyn": args.max_step_dyn,
        "output": args.output,
        "nonlinear_files": None if args.nonlinear_couplings1 is None else (
            args.nonlinear_couplings1, args.nonlinear_couplings2
        ),
    }
    summary = {}
    if args.case in ("binary", "all"):
        result = bound_binary.run(
            semimajor_axis_radii=args.a_rstar,
            eccentricity=args.eccentricity,
            periods=args.periods,
            **common_options,
        )
        summary["binary"] = result.metadata
    if args.case in ("capture", "all"):
        result = tidal_capture.run(
            pericenter_radii=args.rp_rstar,
            v_infinity_kms=args.vinf_kms,
            start_radius_radii=args.start_rstar,
            **common_options,
        )
        summary["capture"] = result.metadata

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for case, metadata in summary.items():
        print(case, json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

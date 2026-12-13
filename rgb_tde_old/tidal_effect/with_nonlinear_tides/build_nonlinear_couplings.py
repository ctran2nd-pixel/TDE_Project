"""Build nonlinear coefficients from eigenfunctions and explicit EOS data.

Example (an explicitly assumed material-polytrope EOS completion):
  python build_nonlinear_couplings.py --star MAMS0p15Msun --modes f \
      --closure fixed-gamma --output data/nonlinear/MAMS0p15Msun-f.npz

For a calibrated EOS, replace --closure by --dgamma-file FILE.npy, containing
the adiabatic derivative on the selected star's radial grid.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from binary_tides import Star
from binary_tides.matching import load_thermodynamics, match_couplings, match_fixed_gamma_closure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--star", default="MAMS0p15Msun")
    parser.add_argument("--modes", choices=["all", "f", "p", "g"], default="f")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--thermodynamics-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    eos = parser.add_mutually_exclusive_group(required=True)
    eos.add_argument("--closure", choices=["fixed-gamma"])
    eos.add_argument("--dgamma-file", type=Path)
    args = parser.parse_args()
    star = Star.load(args.star, data_dir=args.data_dir, modes=args.modes)
    if args.closure:
        coefficients, components = match_fixed_gamma_closure(star, args.thermodynamics_dir)
    else:
        p, gamma, metadata = load_thermodynamics(star, args.thermodynamics_dir)
        derivative = np.load(args.dgamma_file, allow_pickle=False)
        metadata["eos_derivative_source"] = str(args.dgamma_file)
        metadata["eos_closure"] = "user supplied adiabatic derivative"
        coefficients, components = match_couplings(
            star, p, gamma, derivative, provenance=json.dumps(metadata, sort_keys=True)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    coefficients.save(args.output)
    report = {"star": star.name, "mode_orders": star.n_pg.tolist(),
              "stellar_fingerprint": coefficients.fingerprint,
              "provenance": coefficients.provenance,
              "beta": coefficients.beta.tolist(),
              "kappa": coefficients.kappa.tolist(),
              **{key: value.tolist() for key, value in components.items()}}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Saved {args.output} for {len(star.omega)} radial quadrupole modes")


if __name__ == "__main__":
    main()

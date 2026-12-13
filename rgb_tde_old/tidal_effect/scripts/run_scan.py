#!/usr/bin/env python3
r"""Run a parameter scan.

Grid axes are given as comma-separated lists; everything is a Cartesian product.
Survival is recorded rather than fatal, and completed points are skipped on a
rerun, so an interrupted scan is resumed by reissuing the same command.

Examples
--------
Pericentre scan at fixed spin::

    python scripts/run_scan.py --Rp 6,7,8,10,12,15,18,20,25 --out results/rp_scan

Spin dependence at three pericentres. **Note the ``=``**: a value beginning with
a minus sign has to be attached to its option, or argparse reads it as a flag::

    python scripts/run_scan.py --Rp 6.2,8,12 --spin=-0.99,-0.5,0,0.5,0.99 \
        --out results/spin_scan

Stellar-mass dependence, Newtonian::

    python scripts/run_scan.py --star MAMS0p5Msun,MAMS1Msun,MAMS2Msun \
        --orbit newtonian --Rp 15,17,19 --out results/mass_scan

Split across an array job (see ``scripts/scan.sbatch``)::

    python scripts/run_scan.py ... --shard $SLURM_ARRAY_TASK_ID --n-shards 20
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from pertde.scan import make_grid, run_scan  # noqa: E402

DEFAULT_PERTDE = os.environ.get("PERTDE_DIR", os.path.expanduser("~/PerTDE_relatistic"))


def _floats(text: str) -> list[float]:
    return [float(t) for t in text.split(",") if t.strip()]


def _strs(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--star", default="MAMS1Msun")
    ap.add_argument("--Rp", default="8", help="pericentres in GM/c^2")
    ap.add_argument("--spin", default="0",
                    help="spins; use --spin=-0.9,0,0.9 (attached) for negative values")
    ap.add_argument("--MBH", default="1e6", help="black hole masses in Msun")
    ap.add_argument("--orbit", default="kerr", choices=["kerr", "newtonian"])
    ap.add_argument("--N", type=int, default=1501)
    ap.add_argument("--n-particles", type=int, default=200_000)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--legacy-constants", action="store_true",
                    help="reproduce PerTDE's constants exactly")
    ap.add_argument("--star-files", default=os.path.join(DEFAULT_PERTDE, "star-files"))
    ap.add_argument("--gamma-table", default=os.path.join(DEFAULT_PERTDE, "M-gamma.txt"))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true",
                    help="list the grid and exit without computing")
    args = ap.parse_args()

    points = make_grid(
        star=_strs(args.star),
        Rp=_floats(args.Rp),
        spin=_floats(args.spin),
        MBH_msun=_floats(args.MBH),
        orbit=args.orbit,
        N=args.N,
        n_particles=args.n_particles,
        seed=[int(s) for s in _strs(args.seed)],
        legacy_constants=args.legacy_constants,
    )

    if args.n_shards > 1:
        # Deterministic round-robin: every shard sees the same total grid, so a
        # missing shard leaves an obvious gap rather than a silent truncation.
        points = points[args.shard::args.n_shards]
        print(f"shard {args.shard}/{args.n_shards}: {len(points)} points")

    if args.dry_run:
        for p in points:
            print(" ", p.id)
        print(f"{len(points)} points")
        return 0

    if not os.path.isdir(args.star_files):
        print(f"stellar models not found at {args.star_files}", file=sys.stderr)
        return 1

    run_scan(points, args.out, args.star_files, args.gamma_table,
             resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

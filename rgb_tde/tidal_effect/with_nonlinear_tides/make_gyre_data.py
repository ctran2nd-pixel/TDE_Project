#!/usr/bin/env python3
"""Compute the l = 0, 2, 4 modes of the repository MAMS models with GYRE.

Input:  mesa_project/mesa/mams/models/<star>/ (the canonical MESA models; their
        pulse_extras.dat is read directly by bintides, not copied).
Output: mesa_project/results/gyre_results/mams/<star>/
          <star>.mesa (copy of the GYRE input), gyre.l{0,2,4}.in,
          summary.h5 + detail.l2.n*.h5 (l = 2, the layout bintides/pertde read),
          summary.l0.h5 + detail.l0.n*.h5, summary.l4.h5 + detail.l4.n*.h5
        mesa_project/results/gyre_results/mams/mesa_sources.json  (sha256 of the MESA inputs)

GYRE 7.2.1 ($GYRE_DIR), adiabatic, vacuum surface, 4th-order Gauss-Legendre collocation;
the l = 2 settings are those of the earlier PerTDE runs, with a wider frequency scan and
the Eulerian/Lagrangian pressure and potential perturbations added to the detail files.

python make_gyre_data.py [--stars NAME ...] [--jobs 24]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "mesa" / "mams" / "models"
GYRE_OUT = REPO / "results" / "gyre_results" / "mams"
MESA_FILES = ("{name}.mesa", "{name}.profile", "pulse_extras.dat", "metadata.json", "inlist_project")

DETAIL_ITEMS = ("l,n_pg,omega,x,xi_r,xi_h,c_1,As,V_2,Gamma_1,rho,M_r,P,"
                "eul_P,lag_P,eul_Phi,deul_Phi,eul_rho")
SUMMARY_ITEMS = "l,n_pg,n_p,n_g,omega,freq,freq_units,E_norm,R_star,M_star"

# per degree: n_pg range and the dimensionless frequency scans. An inverse-uniform scan alone is
# too coarse for p modes (it missed p5, p6 of MAMS1p5Msun at l = 4), so the p-mode range gets a
# fine linear scan as well; GYRE merges the scan grids.
G_SCAN = ("INVERSE", 0.1, 6.0, 4000)
P_SCAN = ("LINEAR", 0.5, 40.0, 8000)
SETTINGS = {
    0: dict(n_pg_min=1, n_pg_max=30, scans=(P_SCAN,), summary="summary.l0.h5"),
    2: dict(n_pg_min=-20, n_pg_max=20, scans=(G_SCAN, P_SCAN), summary="summary.h5"),
    4: dict(n_pg_min=-20, n_pg_max=20, scans=(G_SCAN, P_SCAN), summary="summary.l4.h5"),
}

SCAN = """&scan
  grid_type = '{0}'
  freq_min = {1}
  freq_max = {2}
  n_freq = {3}
/
"""

INLIST = """&constants
/

&model
  model_type = 'EVOL'
  file = '{model}'
  file_format = 'MESA'
/

&mode
  l = {l}
  n_pg_min = {n_pg_min}
  n_pg_max = {n_pg_max}
/

&osc
  outer_bound = 'VACUUM'
/

&rot
/

&num
  diff_scheme = 'COLLOC_GL4'
/

{scans}
&grid
  w_osc = 10
  w_exp = 2
  w_ctr = 10
/

&ad_output
  summary_file = '{summary}'
  summary_item_list = '{summary_items}'
  detail_template = 'detail.l%l.n%n.h5'
  detail_item_list = '{detail_items}'
  freq_units = 'CYC_PER_DAY'
/

&nad_output
/
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_star(name: str) -> dict:
    """sha256 of the MESA files this star's GYRE run and bintides matching use."""
    return {pattern.format(name=name): sha256(SOURCE / name / pattern.format(name=name))
            for pattern in MESA_FILES}


def run_gyre(name: str, l: int) -> dict:
    work = GYRE_OUT / name
    work.mkdir(parents=True, exist_ok=True)
    model = work / f"{name}.mesa"
    if not model.exists():
        shutil.copyfile(SOURCE / name / f"{name}.mesa", model)
    for old in work.glob(f"detail.l{l}.n*.h5"):
        old.unlink()
    s = SETTINGS[l]
    inlist = work / f"gyre.l{l}.in"
    inlist.write_text(INLIST.format(model=model.name, l=l, summary_items=SUMMARY_ITEMS,
                                    detail_items=DETAIL_ITEMS, n_pg_min=s["n_pg_min"], n_pg_max=s["n_pg_max"],
                                    summary=s["summary"], scans="\n".join(SCAN.format(*g) for g in s["scans"])))
    env = dict(os.environ, OMP_NUM_THREADS="2")
    started = time.time()
    proc = subprocess.run([os.path.join(os.environ["GYRE_DIR"], "bin", "gyre"), inlist.name], cwd=work,
                          env=env, capture_output=True, text=True)
    (work / f"gyre.l{l}.log").write_text(proc.stdout + proc.stderr)
    n_detail = len(list(work.glob(f"detail.l{l}.n*.h5")))
    return {"star": name, "l": l, "returncode": proc.returncode, "seconds": round(time.time() - started, 1),
            "modes": n_detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stars", nargs="*")
    parser.add_argument("--degrees", nargs="*", type=int, default=[0, 2, 4])
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    stars = args.stars or sorted(p.name for p in SOURCE.iterdir() if (p / "pulse_extras.dat").exists())
    manifest_path = GYRE_OUT / "mesa_sources.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"source": "mesa/mams/models", "stars": {}}
    for name in stars:
        manifest["stars"][name] = record_star(name)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    jobs = [(name, l) for name in stars for l in args.degrees]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda job: run_gyre(*job), jobs))
    for r in results:
        print(json.dumps(r), flush=True)
    log = GYRE_OUT / "runs.json"
    previous = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(previous + [dict(r, scans=str(SETTINGS[r["l"]]["scans"])) for r in results],
                              indent=2) + "\n")
    bad = [r for r in results if r["returncode"] != 0 or r["modes"] == 0]
    if bad:
        raise SystemExit(f"{len(bad)} GYRE runs failed: {bad}")


if __name__ == "__main__":
    main()

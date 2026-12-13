#!/usr/bin/env python3
r"""Reproduce the published fallback curves with ``pertde2``.

The strongest end-to-end equivalence test available: the frozen checkout ships
the actual :math:`\dd M/\dd\varepsilon` and :math:`\dd M/\dd T` curves behind the
paper figures, at parameter points recorded in the filenames. If the rewrite
reproduces those, it reproduces the published science, not merely an
intermediate array.

Reference data
--------------
``PerTDE_relatistic/Fallback_Data/<kind>_<obs>_m<M>_rp<Rp>[_a<spin>].txt``,
JSON with ``x`` and ``y``:

===========  =========================================
``kind``     ``n`` Newtonian, ``rel_sch`` Schwarzschild,
             ``rel_p`` prograde, ``rel_r`` retrograde
``obs``      ``e`` for dM/de, ``t`` for dM/dT
``m``        stellar mass in solar masses
``rp``       pericentre in GM/c^2  (``15p1`` = 15.1)
``a``        spin magnitude; the sign comes from ``kind``
===========  =========================================

Usage::

    python scripts/reproduce_paper_figures.py                 # compare + figures
    python scripts/reproduce_paper_figures.py --no-figures    # numbers only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from pertde import (  # noqa: E402
    Star,
    UnitSystem,
    find_disruption,
    quadrupole,
    threshold_energy,
    tidal_energy,
)
from pertde.backends import kerr, newtonian  # noqa: E402
from pertde.debris import Fate, compute_debris  # noqa: E402
from pertde.disruption import NoDisruption  # noqa: E402
from pertde.response import mode_amplitudes  # noqa: E402
from pertde.star import gamma_of_mass  # noqa: E402
from pertde.units import CONSTANTS_PERTDE_LEGACY  # noqa: E402

PERTDE = os.environ.get("PERTDE_DIR", os.path.expanduser("~/PerTDE_relatistic"))
DATA = os.path.join(PERTDE, "Fallback_Data")
STAR_FILES = os.path.join(PERTDE, "star-files")
GAMMA_TABLE = os.path.join(PERTDE, "M-gamma.txt")

#: The published curves come from the legacy constant set; using the
#: self-consistent one would shift every length by 4.6e-5 and muddy the
#: comparison with an irrelevant offset.
CONSTANTS = CONSTANTS_PERTDE_LEGACY

_PATTERN = re.compile(
    r"^(?P<kind>n|rel_sch|rel_p|rel_r)_(?P<obs>[et])_m(?P<mass>[\dp]+)"
    r"_rp(?P<rp>[\dp_]+?)(?:_a(?P<spin>[\dp]+))?\.txt$")


def _num(token: str) -> float:
    """``15p1`` -> 15.1, ``15_2`` -> 15.2 (both spellings appear in the data)."""
    return float(token.replace("p", ".").replace("_", "."))


def parse_name(fname: str) -> dict | None:
    m = _PATTERN.match(fname)
    if m is None:
        return None
    kind = m.group("kind")
    spin = _num(m.group("spin")) if m.group("spin") else 0.0
    if kind == "rel_r":
        spin = -spin                      # retrograde carries a negative spin
    return {
        "file": fname,
        "kind": kind,
        "observable": m.group("obs"),
        "star": f"MAMS{m.group('mass')}Msun",
        "Rp": _num(m.group("rp")),
        "spin": 0.0 if kind == "n" else spin,
        "backend": newtonian if kind == "n" else kerr,
    }


def load_curve(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path) as fh:
        d = json.load(fh)
    return np.asarray(d["x"], dtype=float), np.asarray(d["y"], dtype=float)


# ----------------------------------------------------------------------
def run_case(case: dict, n_particles: int, N: int, seed: int = 0):
    """Run ``pertde2`` at a published parameter point."""
    star = Star.load(os.path.join(STAR_FILES, case["star"]))
    units = UnitSystem(1e6, star.M_star_g, star.R_star_cm, constants=CONSTANTS)
    backend = case["backend"]

    orb = backend.orbit(Rp=case["Rp"], N=N, spin=case["spin"],
                        mass_ratio=units.mass_ratio)
    field = backend.tidal_field(orb)
    Q = quadrupole(star, units, field)
    gamma = gamma_of_mass(star.M_star_msun, GAMMA_TABLE)
    disr = find_disruption(orb, tidal_energy(field, Q),
                           threshold_energy(star, units, gamma))
    q_tde = mode_amplitudes(star, units, field, at_tau=disr.tau)
    cloud = compute_debris(star, units, orb, disr, backend, q_tde,
                           n_particles=n_particles, seed=seed)
    return orb, disr, cloud, units


def compare(case: dict, cloud, units, orb) -> dict:
    r"""Compare against the published curve on its own abscissa.

    ``dM/de`` is compared directly. ``dM/dT`` is compared in the published
    normalisation, :math:`T/\Delta T` with
    :math:`\Delta T = GM_{\rm BH}/\Delta\varepsilon^{3/2}`, which is what the
    reference files use.
    """
    x_ref, y_ref = load_curve(os.path.join(DATA, case["file"]))

    if case["observable"] == "e":
        edges = np.empty(len(x_ref) + 1)
        edges[1:-1] = 0.5 * (x_ref[1:] + x_ref[:-1])
        edges[0] = x_ref[0] - 0.5 * (x_ref[1] - x_ref[0])
        edges[-1] = x_ref[-1] + 0.5 * (x_ref[-1] - x_ref[-2])
        y_new, _ = np.histogram(cloud.energy_over_delta_eps, bins=edges, density=True)
    else:
        delta_T = 1.0 / cloud.delta_epsilon**1.5      # GM_BH = 1 in BH units
        T = cloud.fallback_time[cloud.fate == Fate.BOUND] / delta_T
        edges = np.empty(len(x_ref) + 1)
        lg = np.log10(x_ref)
        edges[1:-1] = 10 ** (0.5 * (lg[1:] + lg[:-1]))
        edges[0] = 10 ** (lg[0] - 0.5 * (lg[1] - lg[0]))
        edges[-1] = 10 ** (lg[-1] + 0.5 * (lg[-1] - lg[-2]))
        counts, _ = np.histogram(T, bins=edges)
        y_new = counts * cloud.mass_fraction / np.diff(edges)

    # Compare only where the reference has real support; the tails are Monte
    # Carlo noise on both sides and a relative comparison there is meaningless.
    mask = y_ref > 0.05 * y_ref.max()
    rel = np.abs(y_new[mask] - y_ref[mask]) / y_ref[mask]
    return {
        "x_ref": x_ref, "y_ref": y_ref, "y_new": y_new, "mask": mask,
        "median_rel": float(np.median(rel)),
        "p90_rel": float(np.percentile(rel, 90)),
        "peak_ref": float(x_ref[np.argmax(y_ref)]),
        "peak_new": float(x_ref[np.argmax(y_new)]),
    }


# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-particles", type=int, default=400_000)
    ap.add_argument("--N", type=int, default=2001)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on the filename")
    args = ap.parse_args()

    if not os.path.isdir(DATA):
        print(f"reference data not found at {DATA}", file=sys.stderr)
        return 1

    cases = [c for c in (parse_name(f) for f in sorted(os.listdir(DATA))) if c]
    if args.only:
        cases = [c for c in cases if args.only in c["file"]]

    results = []
    print(f"{'file':<34}{'star':>12}{'Rp':>7}{'a':>7}{'R_TDE/Rp':>10}"
          f"{'median':>9}{'p90':>8}")
    print("-" * 88)
    for case in cases:
        try:
            orb, disr, cloud, units = run_case(case, args.n_particles, args.N)
        except NoDisruption as exc:
            print(f"{case['file']:<34}{case['star']:>12}{case['Rp']:>7.4g}"
                  f"{case['spin']:>+7.2f}   no disruption (ratio {exc.ratio:.3f})")
            continue
        except Exception as exc:                                  # noqa: BLE001
            print(f"{case['file']:<34}  ERROR {type(exc).__name__}: {exc}")
            continue
        cmp = compare(case, cloud, units, orb)
        results.append({"case": case, "cmp": cmp, "cloud": cloud, "disr": disr})
        print(f"{case['file']:<34}{case['star']:>12}{case['Rp']:>7.4g}"
              f"{case['spin']:>+7.2f}{disr.R/orb.Rp:>10.4f}"
              f"{100*cmp['median_rel']:>8.1f}%{100*cmp['p90_rel']:>7.1f}%")

    if results:
        med = np.median([r["cmp"]["median_rel"] for r in results])
        print("-" * 88)
        print(f"{len(results)} curves reproduced; median-of-medians "
              f"{100*med:.1f}%")

    if not args.no_figures and results:
        _make_figures(results)
    return 0


def _make_figures(results) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = os.path.join(ROOT, "figures")
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "figure.figsize": (12, 4.6),
                         "axes.linewidth": 1.2})

    by_obs = {"e": [r for r in results if r["case"]["observable"] == "e"],
              "t": [r for r in results if r["case"]["observable"] == "t"]}

    for obs, rs in by_obs.items():
        if not rs:
            continue
        n = min(len(rs), 6)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), squeeze=False)
        for ax, r in zip(axes[0], rs[:n]):
            c, m = r["case"], r["cmp"]
            ax.plot(m["x_ref"], m["y_ref"], lw=5, alpha=0.35, color="C1",
                    label="published")
            ax.plot(m["x_ref"], m["y_new"], lw=1.6, color="C0", label="pertde2")
            if obs == "t":
                ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_xlabel(r"$T/\Delta T$")
                ax.set_ylim(max(m["y_ref"].max() * 1e-4, 1e-12), m["y_ref"].max() * 3)
            else:
                ax.set_xlabel(r"$\varepsilon/\Delta\varepsilon$")
                ax.set_xlim(-2, 2)
            ax.set_title(f"{c['star'][4:]}  $R_p$={c['Rp']:g}  $a$={c['spin']:+g}",
                         fontsize=10)
            ax.legend(fontsize=8)
        axes[0][0].set_ylabel(r"$\mathrm{d}M/\mathrm{d}\varepsilon$" if obs == "e"
                              else r"$\mathrm{d}M/\mathrm{d}T$")
        fig.tight_layout()
        path = os.path.join(outdir, f"paper_reproduction_{obs}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    raise SystemExit(main())

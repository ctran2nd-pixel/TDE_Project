#!/usr/bin/env python3
r"""Density profiles :math:`\rho(r)` of the MAMS stellar models, one linear panel per star.

Reads every star in ``$PERTDE_DIR/star-files`` (default ``~/PerTDE_relatistic``)
with :class:`pertde.Star`, the same GYRE models the TDE calculations use, and
plots the unperturbed density in g cm^-3 against :math:`r/R_\star`
(``Star.rho`` is in :math:`M_\star/R_\star^3`, converted with the model's own
mass and radius). Writes ``figures/stellar_density/mams_density_profiles.{pdf,png}``.
Needs numpy, matplotlib, h5py (through pertde). Usage::

    python scripts/stellar_density.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from pertde import Star  # noqa: E402

STYLE = {"font.size": 15, "axes.labelsize": 20, "xtick.labelsize": 14, "ytick.labelsize": 14,
         "lines.linewidth": 2.2, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
         "ytick.right": True, "savefig.dpi": 300, "pdf.fonttype": 42}
MSUN_G, RSUN_CM = 1.98847e33, 6.957e10


def mass_of(name: str) -> float:
    """``MAMS1p5Msun`` -> 1.5."""
    return float(name[4:-4].replace("p", "."))


def load_profiles(star_dir: Path) -> list[dict]:
    """Every star's radius grid, density in g cm^-3, mass and radius, sorted by mass."""
    out = []
    for name in sorted((p.name for p in star_dir.iterdir() if p.name.startswith("MAMS")), key=mass_of):
        star = Star.load(str(star_dir / name))
        rho_cgs = star.rho * star.M_star_g / star.R_star_cm**3
        out.append({"name": name, "x": star.x, "rho": rho_cgs,
                    "M": star.M_star_g / MSUN_G, "R": star.R_star_cm / RSUN_CM})
    return out


def plot_profiles(profiles: list[dict], ncols: int = 5):
    """One linear density panel per star, each with its own density range; returns the figure."""
    nrows = -(-len(profiles) // ncols)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.7 * nrows),
                                 sharex=True, constrained_layout=True)
        for ax, p in zip(axes.flat, profiles):
            ax.plot(p["x"], p["rho"], color="C0")
            ax.text(0.95, 0.92, rf"${mass_of(p['name']):g}\,M_\odot$", transform=ax.transAxes,
                    ha="right", va="top", fontsize=16)
            ax.text(0.95, 0.76, rf"$R_\star={p['R']:.2f}\,R_\odot$", transform=ax.transAxes,
                    ha="right", va="top", fontsize=14)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.set_ylim(0, 1.08 * p["rho"].max())
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for ax in axes.flat[len(profiles):]:
            ax.set_visible(False)
        fig.supxlabel(r"$r/R_\star$", fontsize=20)
        fig.supylabel(r"$\rho\ (\mathrm{g\,cm^{-3}})$", fontsize=20)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pertde-dir", type=Path,
                    default=Path(os.environ.get("PERTDE_DIR", "~/PerTDE_relatistic")).expanduser())
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "stellar_density")
    args = ap.parse_args(argv)
    profiles = load_profiles(args.pertde_dir / "star-files")
    fig = plot_profiles(profiles)
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"mams_density_profiles.{ext}", bbox_inches="tight")
    plt.close(fig)
    for p in profiles:
        print(f"{p['name']:<14} M={p['M']:<5g} R={p['R']:.3f} Rsun  rho_c={p['rho'][0]:.3g} g/cm^3  "
              f"rho_surf={p['rho'][-1]:.2e}  n_points={len(p['x'])}")
    print(f"wrote {args.out}/mams_density_profiles.pdf and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

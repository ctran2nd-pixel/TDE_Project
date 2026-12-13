#!/usr/bin/env python3
r"""Overview figures of the two examples, redrawn from the saved runs.

Reads ``<case>.npz/.json`` and ``<case>_point_mass.npz/.json`` written by
``scripts/binary_examples.py`` and writes ``<case>_overview.pdf`` and ``.png``
(300 dpi); everything is recomputed from the saved states with
:mod:`bintides.diagnostics`. Lengths are in star 1's radius :math:`R_1`,
energies in :math:`E_\star=GM_1^2/R_1`. Six panels, as in the original
``make_figures.py``:

(a) barycentric tracks of the two stellar centres, point-mass control dashed;
(b) separation, with the contact distance :math:`R_1+R_2`;
(c) bound: energy exchange :math:`\Delta E_{\rm orb}`, :math:`\Delta E_{\rm modes}`,
    :math:`\Delta E_{\rm int}`; capture: :math:`E_{\rm orb}` across the passage;
(d) the deformed surfaces at the (last, for the bound run) pericentre, at their
    physical size -- no amplification -- over the undeformed spheres (dashed);
(e) bound: pericentre rotation measured from the pericentre events; capture:
    the energy exchange;
(f) drift of :math:`H` and :math:`\boldsymbol J` (samples where it is exactly
    zero are not drawn on the log axis).

The bound run's time axis is in initial Kepler periods :math:`P_0`; the
capture's is hours from the coupled run's first pericentre (from its sampled
minimum separation if no pericentre event exists), and its control is shown
against the same epoch. Usage::

    python scripts/binary_figures.py [--case binary|capture|all]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bintides.bodies import Binary  # noqa: E402
from bintides.diagnostics import (  # noqa: E402
    angular_momenta,
    body_positions,
    displacement_amplitudes,
    energies,
)
from bintides.density import surface_contour  # noqa: E402
from bintides.initial import kepler_period  # noqa: E402
from bintides.io import load  # noqa: E402

STYLE = {
    "font.size": 16, "axes.labelsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 15, "lines.linewidth": 2.2, "lines.markersize": 6,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    "axes.grid": True, "grid.alpha": 0.3,
}
STARS = ("#17688b", "#ce8623")              # star 1, star 2
CONTROL = "#858b93"
EXCHANGE = (("orb", "#17688b"), ("modes", "#ce8623"), ("int", "#7d6098"))
CONTACT = "#b84045"


def load_case(directory: Path, stem: str):
    """``(binary, traj)`` of one saved run; needs no star files."""
    traj = load(directory / stem)
    return Binary.from_spec(traj.meta["binary"], from_files=False), traj


def time_axis(binary, traj, reference, case):
    """Initial Kepler periods (bound) or hours from ``reference`` (capture)."""
    if case == "binary":
        return traj.t / reference
    return binary.units.to_hours(traj.t - reference)


def epoch(traj) -> float:
    """First pericentre event, else the sampled minimum separation."""
    if len(traj.pericentres):
        return float(traj.pericentres.times[0])
    return float(traj.t[np.argmin(traj.separation)])


def panel_tracks(ax, binary, traj, control, control_binary, R1):
    for A, color in enumerate(STARS):
        ref = body_positions(control_binary, control.R)[A] / R1
        ax.plot(ref[0], ref[1], color=CONTROL, ls="--", lw=1.4,
                label="point masses" if A == 0 else None)
        path = body_positions(binary, traj.R)[A] / R1
        ax.plot(path[0], path[1], color=color, lw=1.6, label=f"star {A + 1}")
        ax.plot(*path[:2, 0], "o", mfc="white", mec=color, mew=1.5, ms=8)
        ax.plot(*path[:2, -1], "o", color=color, ms=7)
    ax.plot(0, 0, "+", color="k", ms=12, mew=1.6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$x/R_1$")
    ax.set_ylabel(r"$y/R_1$")
    ax.legend(loc="upper right")


def panel_surfaces(ax, binary, traj, index, R1):
    positions = body_positions(binary, traj.R[:, index]) / R1
    tracks = body_positions(binary, traj.R) / R1
    q = displacement_amplitudes(binary, traj.y[:, index])
    extent = 0.0
    for A, (body, color) in enumerate(zip(binary.bodies, STARS)):
        size = body.radius / R1
        ax.plot(tracks[A, 0], tracks[A, 1], color=color, lw=1, alpha=0.3)
        if body.n_modes:
            contour = positions[A, :2, None] + size * surface_contour(body, q[A])[:2]
            ax.add_patch(Polygon(contour.T, closed=True, fc=color, ec=color, alpha=0.8))
            extent = max(extent, np.max(np.abs(contour)))
        ax.add_patch(Circle(positions[A, :2], size, fill=False, ec="white", ls="--", lw=1.2))
        ax.text(*positions[A, :2], str(A + 1), ha="center", va="center", color="white",
                fontsize=16, weight="bold")
    margin = max(3.7, 1.22 * extent)
    ax.set(xlim=(-margin, margin), ylim=(-margin, margin))
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x/R_1$")
    ax.set_ylabel(r"$y/R_1$")


def panel_exchange(ax, x, E, E_star, xlabel):
    terms = {"orb": E.E_orb, "modes": E.E_modes_total, "int": E.E_int}
    for name, color in EXCHANGE:
        series = terms[name]
        ax.plot(x, 1e4 * (series - series[0]) / E_star, color=color,
                label=rf"$\Delta E_{{\rm {name}}}$")
    ax.axhline(0.0, color=CONTROL, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Delta E\,/\,(10^{-4}E_\star)$")
    ax.legend(loc="best")


def panel_drift(ax, binary, traj, x, E, E_star, xlabel):
    J = angular_momenta(binary, traj).J_total
    dE = np.abs(E.E_total - E.E_total[0]) / E_star
    dJ = np.linalg.norm(J - J[:, :1], axis=0) / np.linalg.norm(J[:, 0])
    for series, color, label in (
            (dE, STARS[0], r"$|H(t)-H(0)|/E_\star$"),
            (dJ, STARS[1], r"$|\mathbf{J}(t)-\mathbf{J}(0)|/|\mathbf{J}(0)|$")):
        ax.semilogy(x, np.where(series > 0, series, np.nan), color=color, lw=1.2, label=label)
    ax.set_ylim(top=100 * max(dE.max(), dJ.max()))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relative drift")
    ax.legend(loc="upper right")


def overview(directory: Path, case: str):
    """Draw the six-panel overview of ``case`` (``"binary"`` or ``"capture"``)."""
    binary, traj = load_case(directory, case)
    control_binary, control = load_case(directory, f"{case}_point_mass")
    R1, E_star = binary.radii[0], binary.body1.energy_scale
    if case == "binary":
        reference = kepler_period(binary, traj.meta["initial"]["a"])
        xlabel = r"$t/P_0$"
        snapshot = float(traj.pericentres.times[-1]) if len(traj.pericentres) else epoch(traj)
    else:
        reference = snapshot = epoch(traj)
        xlabel = r"$t-t_{\rm p}$ (h)"
    x = time_axis(binary, traj, reference, case)
    xc = time_axis(control_binary, control, reference, case)
    E = energies(binary, traj)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(20, 12), constrained_layout=True)
        ax = axes.ravel()
        panel_tracks(ax[0], binary, traj, control, control_binary, R1)

        ax[1].plot(xc, control.separation / R1, color=CONTROL, ls="--", label="point masses")
        ax[1].plot(x, traj.separation / R1, color=STARS[0], label="dynamical tides")
        ax[1].axhline(binary.contact_radius / R1, color=CONTACT, ls=":", label=r"$R_1+R_2$")
        ax[1].set(xlabel=xlabel, ylabel=r"$R/R_1$")
        if case == "binary":
            ax[1].set_ylim(0.0, 1.15 * np.max(traj.separation) / R1)
            ax[1].legend(loc="lower center", ncol=3)
        else:
            ax[1].legend(loc="upper center")

        panel_surfaces(ax[3], binary, traj, int(np.argmin(np.abs(traj.t - snapshot))), R1)
        panel_drift(ax[5], binary, traj, x, E, E_star, xlabel)

        if case == "binary":
            panel_exchange(ax[2], x, E, E_star, xlabel)
            for run, run_binary, color, style, label in (
                    (traj, binary, STARS[0], "o-", "dynamical tides"),
                    (control, control_binary, CONTROL, "--", "point masses")):
                if len(run.pericentres):
                    R_ev = run_binary.layout.unpack(run.pericentres.states)[0]
                    angle = np.unwrap(np.arctan2(R_ev[1], R_ev[0]))
                    ax[4].plot(run.pericentres.times / reference, np.rad2deg(angle - angle[0]),
                               style, color=color, label=label)
            ax[4].set(xlabel=xlabel, ylabel=r"$\Delta\varpi$ (deg)")
            ax[4].legend(loc="upper left")
        else:
            window = (max(x[0], -2.0), min(x[-1], 2.0))
            E_control = energies(control_binary, control).E_orb
            ax[2].plot(xc, 1e4 * E_control / E_star, color=CONTROL, ls="--",
                       label="point masses")
            ax[2].plot(x, 1e4 * E.E_orb / E_star, color=STARS[0], label="dynamical tides")
            ax[2].axhline(0.0, color=CONTACT, ls=":", lw=1.2)
            ax[2].set(xlabel=xlabel, ylabel=r"$E_{\rm orb}/(10^{-4}E_\star)$", xlim=window)
            ax[2].legend(loc="lower left")
            panel_exchange(ax[4], x, E, E_star, xlabel)
            ax[4].set_xlim(*window)
        for letter, a in zip("abcdef", ax):
            a.set_title(f"({letter})", loc="left", fontsize=18)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=["all", "binary", "capture"], default="all")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "binary")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "binary")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for case in (("binary", "capture") if args.case == "all" else (args.case,)):
        fig = overview(args.results, case)
        with plt.rc_context(STYLE):
            for suffix in (".pdf", ".png"):
                fig.savefig(args.out / f"{case}_overview{suffix}", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out / case}_overview.pdf/.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

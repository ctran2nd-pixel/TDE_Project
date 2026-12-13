"""Figure for giant_pertde.py: peak absorbed energy versus pericentre.

One panel per star. Each curve is max E_Q / (gamma |U|) against Rp / r_t on
log-log axes; the dashed horizontal line at 1 is the disruption threshold, and
a dot marks the critical pericentre (where the curve crosses 1).
PNG/PDF go to `figure_dir`; caption.txt and figure_metadata.json go to `output`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STYLE = {"font.size": 16, "axes.labelsize": 20, "xtick.labelsize": 15, "ytick.labelsize": 15,
         "legend.fontsize": 14, "lines.linewidth": 2.2, "lines.markersize": 6,
         "mathtext.fontset": "stix", "font.family": "STIXGeneral",
         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300}
COLORS = {"newtonian": "#0072B2", "schwarzschild": "#D55E00"}
LINESTYLES = {"newtonian": "-", "schwarzschild": "--"}


def star_label(case):
    """'8M_40R' -> '8 Msun, 40 Rsun' in mathtext."""
    mass, radius = (part[:-1] for part in case.split("_"))
    return rf"${mass}\,M_\odot,\ {radius}\,R_\odot$"


def read_runs(input_dirs):
    """All reports of completed runs, and their manifests."""
    manifests = []
    reports = []
    for folder in (Path(p).expanduser().resolve() for p in input_dirs):
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("state") != "completed_exploratory":
            raise ValueError(f"{folder}: scan is not complete")
        manifests.append(manifest)
        for run in manifest["runs"]:
            reports.append(json.loads((folder / run["report"]).read_text()))
    if not reports:
        raise ValueError("No saved scan results")
    return manifests, reports


def plot_scan(input_dirs, output, figure_dir=None):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    manifests, reports = read_runs(input_dirs)
    black_hole_masses = {float(m["configuration"]["mbh"]) for m in manifests}
    if len(black_hole_masses) != 1:
        raise ValueError("Cannot combine different black-hole masses")
    cases = list(dict.fromkeys(report["case"] for report in reports))      # in order of appearance

    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    figure_dir = output if figure_dir is None else Path(figure_dir).expanduser().resolve()
    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = "critical_pericentre_" + "_".join(case.replace("_", "") for case in cases)

    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(cases), figsize=(6.25 * len(cases), 5), sharey=True,
                                 layout="constrained", squeeze=False)
        for ax, case in zip(axes[0], cases):
            for report in (r for r in reports if r["case"] == case):
                x = np.array([row["Rp_over_rt"] for row in report["evaluations"]])
                y = np.array([row["peak_ratio"] for row in report["evaluations"]])
                order = np.argsort(x)
                critical = report["sensitivity"]["1.0"]["largest_observed_crossing"]
                label = report["theory"].capitalize()
                label += f" ($R_{{p,c}}/r_t={critical['root']:.3f}$)" if critical else " (unbracketed)"
                ax.plot(x[order], y[order], color=COLORS[report["theory"]],
                        linestyle=LINESTYLES[report["theory"]], label=label)
                if critical:
                    ax.plot(critical["root"], 1, marker="o", color=COLORS[report["theory"]], linestyle="none")
            ax.axhline(1, color="0.45", linestyle="--", linewidth=1.5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"$R_p/r_t$")
            ax.grid(alpha=0.15)
            ax.text(0.96, 0.96, star_label(case), transform=ax.transAxes, ha="right", va="top", fontsize=16)
            ax.legend(frameon=False, loc="lower left")
        axes[0][0].set_ylabel(r"$\max_\tau E_Q/(\gamma |U|)$")
        fig.savefig(figure_dir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(figure_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    stars = {case: next(m["stars"][case] for m in manifests if case in m["stars"]) for case in cases}
    spectra = "; ".join(f"{case}: {stars[case]['count']} l=2 modes, "
                        f"{stars[case]['omega_min']:.5g} <= omega <= {stars[case]['omega_max']:.5g}" for case in cases)
    caption = (f"Peak quadrupolar energy divided by gamma times binding energy versus pericentre in tidal-radius units, "
               f"for a {next(iter(black_hole_masses)):.6g}-solar-mass black hole on nonspinning, marginally bound "
               "equatorial orbits. Solid and dashed curves show Newtonian and Schwarzschild calculations; markers "
               f"show the critical pericentres. The finite input spectra are {spectra}; these are not complete spectra. "
               "The mass-only gamma calibration is from middle-age main-sequence models and is not validated for "
               "giant-star disruption or envelope stripping.\n"
               "Calibration context: https://arxiv.org/html/2504.16025v2\n")
    (output / "caption.txt").write_text(caption)
    (output / "figure_metadata.json").write_text(json.dumps({
        "inputs": [str(Path(p).expanduser().resolve()) for p in input_dirs],
        "figures": [str(figure_dir / f"{stem}.{ext}") for ext in ("png", "pdf")],
        "reports": [{"case": r["case"], "theory": r["theory"]} for r in reports],
    }, indent=2) + "\n")
    return figure_dir / f"{stem}.png"

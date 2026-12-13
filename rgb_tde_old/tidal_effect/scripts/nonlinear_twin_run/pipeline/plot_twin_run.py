#!/usr/bin/env python3
r"""The comparison figure of the twin-binary runs: tidal energy, linear vs cubic vs cubic + quartic.

Reads the trajectories written by ``twin_run.py`` and recomputes, with the same binaries
(and therefore the same Hamiltonians):

* top row -- the total mode energy of both stars,
  :math:`E_{\rm modes}=\sum_A\big[\tfrac12\sum_n(p_n^2+\omega_n^2u_n^2)+V_{3,A}+V_{4,A}\big]`
  (log scale: the large reversible tide at pericentre and the energy left in the stars);
* bottom row -- the change of the mode energy relative to linear,
  :math:`\Delta E_{\rm modes}/\bar E_{\rm modes}^{\rm lin}`, where
  :math:`\Delta E_{\rm modes}=E_{\rm modes}-E_{\rm modes}^{\rm lin}` and
  :math:`\bar E^{\rm lin}` is the median linear mode energy at the sampled post-pericentre,
  far-separation reference points.
  It is shown only while the separation exceeds ``FAR`` (6 R*): during the
  close passages the mode energy is dominated by the reversible tide and the runs differ mainly
  by small timing offsets. A deliberately short run with no outbound far-separation sample is
  instead normalized by its positive peak linear mode energy; that different normalization is
  stated directly on its ordinate.

The comparison uses the ``summary.json`` saved with a run as its complete provenance record.
It reconstructs its :class:`RunConfig`, opens only its recorded coupling archive (never matching
or rebuilding one), and requires each trajectory's saved binary specification to equal the
reconstructed binary. If a nonlinear trajectory has a different time grid or ends early, the
linear energy is linearly interpolated onto the nonlinear samples inside their common time
interval; samples outside that interval are omitted from the differential panel.

Energies in :math:`GM_\odot^2/R_\odot`, time in hours.

Run
---
    python scripts/nonlinear_twin_run/pipeline/plot_twin_run.py
    (default input results/nonlinear_twin_run_cubic_p2,
     output figures/nonlinear_twin_run_cubic_p2/mode_energy.{pdf,png})
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_run import DEFAULT_RESULTS, REPO, RunConfig, make_binaries, make_body  # noqa: E402

from bintides.couplings import Couplings, archive_paths, archive_stem  # noqa: E402
from bintides.diagnostics import energies  # noqa: E402
from bintides.io import load  # noqa: E402

STYLE = {"font.size": 16, "axes.labelsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
         "legend.fontsize": 15, "lines.linewidth": 2.2, "figure.dpi": 150, "savefig.dpi": 300,
         "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix", "font.family": "STIXGeneral"}
LOOK = {"linear": dict(color="black", ls="-", lw=2.6, label="linear"),
        "cubic": dict(color="#0072B2", ls="--", label="cubic"),
        "quartic": dict(color="#D55E00", ls=":", lw=2.8, label="cubic + quartic")}
FAR = 6.0                                     # separation (in R*) beyond which the stars count as apart
DEFAULT_FIGURE = REPO / "figures" / "nonlinear_twin_run_cubic_p2" / "mode_energy"


def _read_summary(results: Path) -> tuple[Path, dict]:
    """Return the required saved run record, with an error suitable for CLI users."""
    summary = Path(results) / "summary.json"
    if not summary.is_file():
        raise FileNotFoundError(f"{summary}: plotting needs the run summary, not an unlabeled trajectory set")
    raw = json.loads(summary.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{summary}: expected a JSON object")
    return summary, raw


def _saved_config(summary: Path, raw: dict) -> RunConfig:
    """The exact configuration that wrote ``summary``; never infer it from defaults."""
    if "config" not in raw:
        raise ValueError(f"{summary}: missing saved RunConfig")
    if not isinstance(raw["config"], dict):
        raise ValueError(f"{summary}: saved RunConfig is not an object")
    record = dict(raw["config"])
    try:
        record["modes"] = tuple(record["modes"])
        record["models"] = tuple(record["models"])
        cfg = RunConfig(**record)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{summary}: cannot reconstruct its saved RunConfig: {exc}") from exc
    cfg.validate()
    return cfg


def _recorded_couplings(summary_path: Path, summary: dict, body) -> Couplings:
    """Open and fully check precisely the archive named by the run record."""
    cmeta = summary.get("couplings", {})
    if not isinstance(cmeta, dict):
        raise ValueError(f"{summary_path}: couplings record is not an object")
    required = ("path", "fingerprint", "content_hash", "parts", "matching_request")
    missing = [key for key in required if key not in cmeta or cmeta[key] in (None, "")]
    if missing:
        raise ValueError(f"{summary_path}: incomplete coupling provenance (missing {', '.join(missing)})")
    stem = archive_stem(cmeta["path"])
    for path in archive_paths(stem):
        if not path.is_file():
            raise FileNotFoundError(f"{path}: recorded coupling archive is missing; plotting never rebuilds it")
    couplings = Couplings.load(stem, body=body)
    if cmeta["content_hash"] != couplings.content_hash:
        raise ValueError(f"{summary_path}: coupling content hash does not match {stem}")
    if cmeta["fingerprint"] != couplings.fingerprint:
        raise ValueError(f"{summary_path}: coupling fingerprint does not match {stem}")
    if sorted(cmeta["parts"]) != sorted(couplings.parts):
        raise ValueError(f"{summary_path}: recorded coupling parts do not match {stem}")
    if cmeta["matching_request"] != couplings.provenance.get("matching_request"):
        raise ValueError(f"{summary_path}: recorded matching request does not match {stem}")
    couplings.check_sources(body)
    return couplings


def _scenario_label(scenario: str, cfg: RunConfig) -> str:
    """The saved initial-orbit parameters, rather than an old canonical caption."""
    if scenario == "bound":
        return rf"bound, $a={cfg.a_over_R:g}R_*$, $e={cfg.eccentricity:g}$"
    if scenario == "encounter":
        return rf"encounter, $r_p={cfg.rp_over_R:g}R_*$"
    return scenario


def _checked_trajectory(path: Path, binary, label: str):
    """Load a labelled trajectory and require its saved binary, including Binary/3, exactly."""
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise FileNotFoundError(f"{path}: {label} is listed in summary.json but its trajectory pair is incomplete")
    traj = load(path)
    saved_spec = traj.meta.get("binary")
    expected_spec = binary.spec()
    if saved_spec != expected_spec:
        raise ValueError(f"{path}: saved binary/coefficient content does not match summary configuration")
    if binary.model is not None and saved_spec.get("format") != "bintides.Binary/3":
        raise ValueError(f"{path}: nonlinear {label} must record bintides.Binary/3 provenance")
    return traj


def figure_data(results: Path, cfg: RunConfig | None = None) -> dict:
    """Load the saved configuration, exact archive, and trajectory pairs for a comparison."""
    results = Path(results)
    summary_path, summary = _read_summary(results)
    saved_cfg = _saved_config(summary_path, summary)
    if cfg is not None and cfg != saved_cfg:
        raise ValueError("the supplied configuration differs from results/summary.json")
    cfg = saved_cfg
    if "linear" not in cfg.models:
        raise ValueError(f"{summary_path}: a comparison requires a saved linear trajectory")
    if not any(model in cfg.models for model in ("cubic", "quartic")):
        raise ValueError(f"{summary_path}: a comparison requires at least one nonlinear trajectory")

    body = make_body(cfg)
    couplings = _recorded_couplings(summary_path, summary, body)
    binaries = make_binaries(body, couplings, cfg.models)
    recorded_runs = summary.get("runs")
    if not isinstance(recorded_runs, dict):
        raise ValueError(f"{summary_path}: missing per-trajectory run records")

    time_unit_hours = float(binaries["linear"].units.to_hours(1.0))
    if not np.isfinite(time_unit_hours) or time_unit_hours <= 0:
        raise ValueError(f"{summary_path}: invalid saved code time unit")
    out = {"_config": cfg, "_time_unit_hours": time_unit_hours,
           "_scenario_labels": {scenario: _scenario_label(scenario, cfg)
                                for scenario in ("bound", "encounter")},
           "_pericentres_hours": {}}
    for scenario in ("bound", "encounter"):
        labels = [f"{scenario}_{model}" for model in cfg.models]
        present = [label for label in labels if label in recorded_runs]
        if not present:
            continue
        missing = sorted(set(labels) - set(present))
        if missing:
            raise ValueError(f"{summary_path}: incomplete {scenario} comparison; missing {', '.join(missing)}")
        out[scenario] = {}
        for model, label in zip(cfg.models, labels):
            traj = _checked_trajectory(results / f"{label}.npz", binaries[model], label)
            energy = np.asarray(energies(binaries[model], traj).E_modes_total, dtype=float)
            separation = np.asarray(traj.separation / float(body.radius), dtype=float)
            if not np.all(np.isfinite(energy)):
                raise ValueError(f"{label}: mode energy contains non-finite values")
            if not np.all(np.isfinite(separation)) or np.any(separation <= 0):
                raise ValueError(f"{label}: separation is non-finite or non-positive")
            out[scenario][model] = (np.asarray(traj.t, dtype=float) * time_unit_hours,
                                    energy, separation)
            if model == "linear":
                out["_pericentres_hours"][scenario] = np.asarray(traj.pericentres.times,
                                                                    dtype=float) * time_unit_hours
    if not any(scenario in out for scenario in ("bound", "encounter")):
        raise ValueError(f"{summary_path}: no complete bound or encounter comparison is recorded")
    return out


def _reference_energy(t: np.ndarray, energy: np.ndarray, separation: np.ndarray,
                      pericentres: np.ndarray) -> tuple[float, str, str]:
    """Return an honest scale for the differential panel.

    The normal scale is the median energy outside ``FAR`` after the first actual
    pericentre event: a numerical reference, not a claim about free or deposited
    energy at finite separation. A short pre-passage demonstration has no such
    reference points, so its clearly labelled alternative is the positive peak
    linear mode energy in the plotted time window.
    """
    post_passage = np.zeros(t.size, dtype=bool)
    if pericentres.size:
        post_passage = t > float(pericentres[0])
    outbound = energy[post_passage & (separation > FAR)]
    outbound = outbound[np.isfinite(outbound) & (outbound > 0)]
    if outbound.size:
        return (float(np.median(outbound)), r"\bar E_{\rm modes}^{\rm lin}",
                r"$\bar E^{\rm lin}_{\rm modes}$: $r>6R_*$, $t>t_{\rm peri}$")

    positive = energy[np.isfinite(energy) & (energy > 0)]
    if not positive.size:
        raise ValueError("linear mode energy has no positive finite samples; cannot normalize the differential panel")
    return (float(np.max(positive)), r"E_{\rm modes,peak}^{\rm lin}",
            r"$E^{\rm lin}_{\rm modes,peak}$: plotted-window peak")


def _difference_on_overlap(t: np.ndarray, energy: np.ndarray, separation: np.ndarray,
                           t_linear: np.ndarray, energy_linear: np.ndarray,
                           separation_linear: np.ndarray, reference_energy: float) -> tuple[np.ndarray, np.ndarray]:
    """Compare on the common time interval, interpolating linear data only if grids differ."""
    lo, hi = max(float(t[0]), float(t_linear[0])), min(float(t[-1]), float(t_linear[-1]))
    overlap = (t >= lo) & (t <= hi)
    if np.count_nonzero(overlap) < 2:
        raise ValueError("linear and nonlinear trajectories have fewer than two overlapping time samples")
    t_common = t[overlap]
    if t_common.shape == t_linear.shape and np.array_equal(t_common, t_linear):
        e_linear = energy_linear
        sep_linear = separation_linear
    else:
        e_linear = np.interp(t_common, t_linear, energy_linear)
        sep_linear = np.interp(t_common, t_linear, separation_linear)
    difference = (energy[overlap] - e_linear) / reference_energy
    difference[(separation[overlap] <= FAR) | (sep_linear <= FAR)] = np.nan
    return t_common, difference


def plot_comparison(data: dict):
    """2 x n_scenarios figure; returns ``(fig, axes)``. Call inside ``plt.rc_context(STYLE)``."""
    import matplotlib.pyplot as plt

    scenarios = [s for s in ("bound", "encounter") if s in data]
    if not scenarios:
        raise ValueError("no bound or encounter data were supplied")
    fig, axes = plt.subplots(2, len(scenarios), figsize=(6.4 * len(scenarios), 8.0), sharex="col",
                             constrained_layout=True, squeeze=False)
    for j, scenario in enumerate(scenarios):
        top, bottom = axes[0, j], axes[1, j]
        if "linear" not in data[scenario]:
            raise ValueError(f"{scenario}: no linear trajectory for comparison")
        t_lin, E_lin, sep_lin = data[scenario]["linear"]
        E_ref, denominator_label, reference_note = _reference_energy(
            t_lin, E_lin, sep_lin, data.get("_pericentres_hours", {}).get(scenario, np.empty(0)))
        for model in ("linear", "cubic", "quartic"):
            if model not in data[scenario]:
                continue
            t, E, sep = data[scenario][model]
            if np.any(E < 0):
                raise ValueError(f"{scenario}_{model}: negative mode energy cannot be represented on the log panel")
            positive = E > 0                       # modes start at rest: E_modes(0) = 0 is off a log axis
            top.semilogy(t[positive], E[positive], **LOOK[model])
            if model != "linear":
                t_common, rel = _difference_on_overlap(t, E, sep, t_lin, E_lin, sep_lin, E_ref)
                bottom.plot(t_common, rel, **LOOK[model])
        top.set_ylabel(r"$E_{\rm modes}$ [$GM_\odot^2/R_\odot$]")
        bottom.set_ylabel(r"$\Delta E_{\rm modes}/" + denominator_label + "$")
        bottom.set_xlabel(r"$t$ [h]")
        bottom.axhline(0, color="0.6", lw=1)
        bottom.text(0.03, 0.96, reference_note, transform=bottom.transAxes,
                    ha="left", va="top", fontsize=14)
        right = scenario == "encounter"
        top.text(0.97 if right else 0.05, 0.05,
                 f"({'ab'[j]}) " + data.get("_scenario_labels", {}).get(scenario, scenario),
                 transform=top.transAxes, ha="right" if right else "left", va="bottom", fontsize=15)
        for ax in (top, bottom):
            ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="upper left", frameon=False)
    return fig, axes


def save_figure(fig, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    stem = Path(stem)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing figure output(s): "
                            + ", ".join(str(path) for path in existing))
    stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig.savefig(paths[0], bbox_inches="tight")
        fig.savefig(paths[1], dpi=300, bbox_inches="tight")
    return paths


def main(argv=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(DEFAULT_RESULTS))
    p.add_argument("--out", default=str(DEFAULT_FIGURE))
    a = p.parse_args(argv)
    data = figure_data(Path(a.results))
    with plt.rc_context(STYLE):
        fig, _ = plot_comparison(data)
        for path in save_figure(fig, Path(a.out)):
            print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

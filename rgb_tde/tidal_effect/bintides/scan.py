r"""Encounter and bound-orbit scans: one recipe, checkpointed and resumable.

A :class:`ScanPoint` names two stars, a mode family, an orbit and the solver
settings in the units of the original examples: lengths in body 1's radius
:math:`R_1`, speeds in km/s, the step cap in body 1's dynamical time
:math:`t_1=\sqrt{R_1^3/GM_1}`. :func:`simulate` turns a point into a
trajectory, and is the one place the example recipes live
(``scripts/binary_examples.py`` and the regression tests call it):

* ``orbit="encounter"`` -- :func:`~bintides.initial.encounter` from
  :math:`R_0` with the modes at rest, stopped at the outbound radius
  :math:`R_0` or after :math:`3\sqrt{R_0^3/GM}`; :math:`v_\infty` defaults to
  :math:`0.02\sqrt{GM_1/R_1}` (7.86 km/s for two 0.15 Msun stars).
* ``orbit="bound"`` -- :func:`~bintides.initial.eccentric` with adiabatic modes,
  for ``periods`` initial Kepler periods.

The three rules of :mod:`pertde.scan` carry over:

* **Every outcome is a result.** Capture, escape, a capture margin too small
  to call, contact and the time limit are statuses (:data:`STATUSES`); only an
  unexpected exception is ``"error"``, and only those are retried.
* **Every output carries its inputs.** Each saved trajectory records its point,
  the package version and the git commit, and so does the manifest.
* **Resume is the default.** The manifest is rewritten after every point, so
  reissuing an interrupted scan skips what is done.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np
from pertde.scan import git_commit

from . import __version__
from .bodies import MODE_KINDS, Binary, TidalBody, default_star_dir, load_star
from .capture import classify
from .diagnostics import run_summary
from .evolve import evolve
from .initial import eccentric, encounter, kepler_period
from .io import save
from .types import Trajectory

#: Orbit families a point can request.
ORBITS: tuple[str, ...] = ("encounter", "bound")

#: Outcomes. ``unresolved``: bound outgoing orbit within the capture margin.
STATUSES: tuple[str, ...] = ("captured", "escaped", "unresolved", "contact", "time_limit",
                             "error")

#: Output samples when a point does not choose: those of the original examples.
DEFAULT_SAMPLES = {"bound": 4801, "encounter": 3601}


@dataclass(frozen=True)
class ScanPoint:
    """One run. Hashable, so it can key a checkpoint.

    Only the fields of the chosen ``orbit`` matter: ``rp, v_inf_kms, start``
    for an encounter, ``a, e, periods`` for a bound orbit.
    """

    star1: str = "MAMS0p15Msun"
    star2: str = "MAMS0p15Msun"
    modes: str = "all"                  #: mode family of both stars, see MODE_KINDS
    orbit: str = "encounter"            #: one of ORBITS
    rp: float = 3.0                     #: point-mass pericentre / R1
    v_inf_kms: float | None = None      #: None: 0.02 sqrt(G M1/R1)
    start: float = 60.0                 #: start and outbound radius / R1
    a: float = 6.0                      #: initial semimajor axis / R1
    e: float = 0.4                      #: initial eccentricity
    periods: float = 8.0                #: duration in initial Kepler periods
    rtol: float = 1e-10
    atol: float = 2e-13
    max_step_dyn: float = 0.12          #: step cap / t1
    samples: int | None = None          #: None: DEFAULT_SAMPLES[orbit]

    def __post_init__(self) -> None:
        if self.orbit not in ORBITS:
            raise ValueError(f"orbit must be one of {ORBITS}, got {self.orbit!r}")
        if self.modes not in MODE_KINDS:
            raise ValueError(f"modes must be one of {MODE_KINDS}, got {self.modes!r}")

    @property
    def n_samples(self) -> int:
        return self.samples or DEFAULT_SAMPLES[self.orbit]

    @property
    def id(self) -> str:
        """Filesystem-safe identifier encoding every parameter that matters."""
        if self.orbit == "encounter":
            v = "vdefault" if self.v_inf_kms is None else f"v{self.v_inf_kms:g}"
            shape = [f"rp{self.rp:g}", v, f"R0{self.start:g}"]
        else:
            shape = [f"a{self.a:g}", f"e{self.e:g}", f"P{self.periods:g}"]
        bits = [self.star1, self.star2, self.modes, self.orbit, *shape, f"rtol{self.rtol:g}",
                f"atol{self.atol:g}", f"dt{self.max_step_dyn:g}", f"n{self.n_samples}"]
        return "__".join(bits).replace(".", "p").replace("+", "p").replace("-", "m")


def make_grid(**axes) -> list[ScanPoint]:
    """Cartesian product of the given axes; scalars are broadcast::

        make_grid(rp=[2.5, 3, 3.5], v_inf_kms=[5, 10, 20], modes="f")
    """
    keys = list(axes)
    values = [np.asarray(v).tolist() if isinstance(v, np.ndarray)
              else list(v) if isinstance(v, (list, tuple)) else [v] for v in axes.values()]
    return [ScanPoint(**dict(zip(keys, combo))) for combo in itertools.product(*values)]


def simulate(point: ScanPoint, star_dir: str | None = None, *,
             label: str | None = None) -> tuple[Binary, Trajectory]:
    r"""Build the binary of ``point`` and integrate it (module docstring).

    Returns
    -------
    binary : Binary
    traj : Trajectory
        ``meta`` holds ``initial`` (the orbit in code units), ``point`` and
        ``git``; :func:`~bintides.evolve.evolve` adds ``label``, ``binary``,
        ``version``.
    """
    stars = {name: load_star(name, star_dir) for name in {point.star1, point.star2}}
    binary = Binary(TidalBody.from_star(stars[point.star1], kind=point.modes),
                    TidalBody.from_star(stars[point.star2], kind=point.modes))
    body1 = binary.body1
    R1 = body1.radius
    if point.orbit == "bound":
        a = point.a * R1
        y0 = eccentric(binary, a, point.e, "adiabatic")
        t_end, outbound = point.periods * kepler_period(binary, a), None
        initial = {"kind": "eccentric", "a": a, "e": point.e, "modes": "adiabatic"}
    else:
        v_inf = (0.02 * math.sqrt(body1.mass / R1) if point.v_inf_kms is None
                 else float(binary.units.velocity_from_kms(point.v_inf_kms)))
        rp, R0 = point.rp * R1, point.start * R1
        y0 = encounter(binary, rp, v_inf, R0)
        t_end, outbound = 3.0 * math.sqrt(R0**3 / binary.total_mass), R0
        initial = {"kind": "encounter", "rp": rp, "v_inf": v_inf, "R0": R0, "modes": "zero"}
    traj = evolve(binary, y0, t_end, samples=point.n_samples, rtol=point.rtol,
                  atol=point.atol, max_step=point.max_step_dyn * body1.dynamical_time,
                  outbound_radius=outbound, label=point.id if label is None else label,
                  meta={"initial": initial, "point": asdict(point), "git": git_commit()})
    return binary, traj


def _finite(x) -> float | None:
    return float(x) if np.isfinite(x) else None


def outcome(binary: Binary, traj: Trajectory) -> tuple[str, dict]:
    r"""Status and the scalars a scan row records (energies in :math:`E_\star=GM_1^2/R_1`).

    ``closest_approach_over_R1`` is the first pericentre event, else the
    sampled minimum separation.
    """
    summary = run_summary(binary, traj)
    R1, E_star = binary.radii[0], binary.body1.energy_scale
    peri = summary["pericenter_radii_rsun"]
    scalars = {
        "termination": traj.termination,
        "nfev": summary["nfev"],
        "closest_approach_over_R1":
            (peri[0] if peri else summary["minimum_sampled_separation_rsun"]) / R1,
        "E_orb_in_over_Estar": summary["E_orb_initial"] / E_star,
        "E_orb_out_over_Estar": summary["E_orb_final"] / E_star,
        "E_modes_out_over_Estar": sum(summary["E_modes_final"]) / E_star,
        "max_surface_bound": max(summary["max_surface_displacement_bound"]),
        "min_enclosure_gap_over_R1": summary["minimum_surface_enclosure_gap_rsun"] / R1,
        "energy_error": summary["max_abs_energy_error"],
    }
    if traj.solver.get("outbound_radius") is None:
        scalars["n_pericentres"] = len(peri)
        scalars["apsidal_advance_deg"] = summary.get("mean_apsidal_advance_degrees")
        return traj.termination, scalars

    result = classify(binary, traj)
    scalars.update({
        "captured": result.captured,
        "phase_robust": result.phase_robust,
        "margin_over_Estar": result.margin / E_star,
        "a_out_over_R1": _finite(result.a_out / R1),
        "e_out": _finite(result.e_out),
        "period_out_days": _finite(binary.units.to_days(result.period_out)),
    })
    if not result.reached_outbound:
        status = traj.termination
    elif result.captured:
        status = "captured"
    else:
        status = "escaped" if result.E_orb_out >= 0 else "unresolved"
    return status, scalars


@dataclass
class ScanResult:
    """Outcome of one point. ``status`` is the first thing to read."""

    point: ScanPoint
    status: str
    seconds: float = 0.0
    message: str = ""
    scalars: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        row = {"id": self.point.id, "status": self.status,
               "seconds": round(self.seconds, 2), **asdict(self.point)}
        if self.message:
            row["message"] = self.message
        row.update(self.scalars)
        return row


def run_point(point: ScanPoint, star_dir: str | None = None,
              outdir: str | None = None) -> ScanResult:
    """Evaluate one point; with ``outdir``, save its trajectory as ``<outdir>/<id>``."""
    started = time.perf_counter()
    try:
        binary, traj = simulate(point, star_dir)
        status, scalars = outcome(binary, traj)
        if outdir is not None:
            save(traj, os.path.join(outdir, point.id))
        return ScanResult(point, status, time.perf_counter() - started, scalars=scalars)
    except Exception as exc:                                      # noqa: BLE001
        return ScanResult(point, "error", time.perf_counter() - started,
                          f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")


def _resolved_star_dir(star_dir: str | None) -> str:
    """The physical GYRE collection a scan invocation requests."""
    path = default_star_dir() if star_dir is None else star_dir
    return os.path.realpath(os.path.abspath(os.path.expanduser(path)))


def _check_cached_source(outdir: str, point: ScanPoint, star_dir: str | None) -> None:
    """Refuse to resume a completed point from a different stellar collection.

    ``ScanPoint.id`` predates the repository-owned GYRE collection and contains
    no source path.  Reusing its old cache after a source change would silently
    mix physically different mode sets.  Check the saved provenance first and
    reload it against the requested source to also catch changed files.
    """
    requested = _resolved_star_dir(star_dir)
    record_path = os.path.join(outdir, point.id + ".json")
    try:
        npz_path = os.path.join(outdir, point.id + ".npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(npz_path)
        with open(record_path) as handle:
            record = json.load(handle)
        spec = record["meta"]["binary"]
        bodies = spec["bodies"]
        if not isinstance(bodies, list) or not all(isinstance(body, dict) for body in bodies):
            raise TypeError("binary bodies are not a list of records")
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"cannot resume {point.id!r}: its saved trajectory lacks a readable binary "
            f"record; rerun with resume=False in a fresh output directory") from exc

    for body in bodies:
        if body.get("source") != "star":
            continue
        recorded = body.get("star_dir")
        if not isinstance(recorded, str):
            raise ValueError(
                f"cannot resume {point.id!r}: saved star {body.get('name')!r} has no "
                "recorded star_dir; rerun in a fresh output directory")
        if os.path.realpath(os.path.abspath(os.path.expanduser(recorded))) != requested:
            raise ValueError(
                f"cannot resume {point.id!r}: cache uses {recorded!r}, but this scan "
                f"requests {requested!r}; choose a fresh output directory")
    try:
        Binary.from_spec(spec, star_dir=requested)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot resume {point.id!r}: current GYRE files in {requested!r} do not "
            "reproduce its saved binary; choose a fresh output directory") from exc


def run_scan(points, outdir: str, star_dir: str | None = None, *, resume: bool = True,
             progress: bool = True) -> list[ScanResult]:
    """Run a grid, saving every trajectory and checkpointing after every point.

    Returns the points computed in this call; with ``resume`` (the default),
    points already in ``<outdir>/manifest.json`` with a status other than
    ``"error"`` are skipped. Every trajectory is saved, so keep ``samples``
    modest in large scans.
    """
    points = list(points)
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, "manifest.json")
    done = ({row["id"]: row for row in load_manifest(outdir)}
            if resume and os.path.exists(manifest_path) else {})
    # Validate all resume candidates before creating or changing any result.
    # A scan can otherwise calculate earlier points before discovering that a
    # later same-id cache came from a different stellar collection.
    for point in points:
        if point.id in done and done[point.id]["status"] != "error":
            _check_cached_source(outdir, point, star_dir)
    git = git_commit()
    rows, results = [], []
    for i, point in enumerate(points, 1):
        if point.id in done and done[point.id]["status"] != "error":
            rows.append(done[point.id])
            if progress:
                print(f"[{i}/{len(points)}] {point.id}  (cached)", flush=True)
            continue
        result = run_point(point, star_dir, outdir)
        results.append(result)
        rows.append(result.to_row())
        if progress:
            print(f"[{i}/{len(points)}] {point.id}  {result.status}  ({result.seconds:.1f}s)",
                  flush=True)
        with open(manifest_path, "w") as fh:
            json.dump({"git": git, "version": __version__, "n_points": len(points),
                       "results": rows}, fh, indent=2, allow_nan=False)
    return results


def load_manifest(outdir: str) -> list[dict]:
    """The rows of ``<outdir>/manifest.json``."""
    with open(os.path.join(outdir, "manifest.json")) as fh:
        return json.load(fh)["results"]

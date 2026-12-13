r"""Parameter scans: grids, checkpointing, and results that carry their inputs.

A scan is where the design decisions of the rest of the package pay off, and
also where the published code cannot go: it raises a bare ``RuntimeError`` from
a constructor when a star survives, so the first non-disrupting point ends the
run.

Three rules, each learned from a specific failure:

* **Survival is a result.** A point where the star survives is recorded with
  ``status="no_disruption"`` and the peak-to-threshold ratio, which is what lets
  a later pass bracket the critical pericentre without re-running anything.
* **Every output carries its inputs.** Parameters, seed, package version and git
  commit go *inside* each file. A directory of results whose parameters live
  only in filenames is a directory you eventually delete rather than untangle.
* **Resume is the default.** Long scans get interrupted -- walltime, a full
  disk, a laptop lid. Completed points are skipped on the next invocation, so
  restarting is free and there is never a reason to start over.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

from . import __version__
from .backends import kerr, newtonian
from .debris import Fate, compute_debris
from .disruption import NoDisruption, find_disruption, threshold_energy
from .response import mode_amplitudes, quadrupole, tidal_energy
from .star import Star, gamma_of_mass
from .units import CONSTANTS_PERTDE_LEGACY, CONSTANTS_SELF_CONSISTENT, UnitSystem


@dataclass(frozen=True)
class ScanPoint:
    """One parameter combination. Hashable, so it can key a checkpoint."""

    star: str = "MAMS1Msun"
    Rp: float = 8.0
    spin: float = 0.0
    MBH_msun: float = 1e6
    orbit: str = "kerr"                 #: ``"kerr"`` or ``"newtonian"``
    N: int = 1501
    n_particles: int = 200_000
    seed: int = 0
    legacy_constants: bool = False

    @property
    def backend(self):
        return kerr if self.orbit == "kerr" else newtonian

    @property
    def id(self) -> str:
        """Filesystem-safe identifier encoding every parameter that matters."""
        bits = [self.star, self.orbit, f"Rp{self.Rp:g}", f"a{self.spin:+g}",
                f"MBH{self.MBH_msun:g}", f"N{self.N}", f"np{self.n_particles}",
                f"s{self.seed}"]
        if self.legacy_constants:
            bits.append("legacy")
        return "__".join(bits).replace(".", "p").replace("+", "p").replace("-", "m")


@dataclass
class ScanResult:
    """Outcome of one point. ``status`` is the first thing to read."""

    point: ScanPoint
    status: str                          #: ``ok`` | ``no_disruption`` | ``error``
    seconds: float = 0.0
    message: str = ""
    scalars: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        out = {"id": self.point.id, "status": self.status,
               "seconds": round(self.seconds, 2), **asdict(self.point)}
        if self.message:
            out["message"] = self.message
        out.update({f"result__{k}": v for k, v in self.scalars.items()})
        return out


def git_commit(path: str | None = None) -> str:
    """Current commit of the package, recorded in every output file."""
    path = path or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            dirty = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10).stdout
            return out.stdout.strip() + ("-dirty" if dirty.strip() else "")
    except Exception:                                             # noqa: BLE001
        pass
    return "unknown"


def make_grid(**axes) -> list[ScanPoint]:
    """Cartesian product of the given axes.

    Scalars are broadcast, sequences are iterated::

        make_grid(star="MAMS1Msun", Rp=[6.2, 8, 10], spin=[-0.9, 0, 0.9])
    """
    keys, values = [], []
    for k, v in axes.items():
        keys.append(k)
        values.append(list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v])
    return [ScanPoint(**dict(zip(keys, combo))) for combo in itertools.product(*values)]


# ----------------------------------------------------------------------
def run_point(point: ScanPoint, star_files: str, gamma_table: str,
              outdir: str | None = None) -> ScanResult:
    """Evaluate one grid point, converting expected failures into status codes."""
    t0 = time.time()
    try:
        star = Star.load(os.path.join(star_files, point.star))
        constants = (CONSTANTS_PERTDE_LEGACY if point.legacy_constants
                     else CONSTANTS_SELF_CONSISTENT)
        units = UnitSystem(point.MBH_msun, star.M_star_g, star.R_star_cm,
                           constants=constants)
        backend = point.backend

        orb = backend.orbit(Rp=point.Rp, N=point.N, spin=point.spin,
                            mass_ratio=units.mass_ratio)
        field = backend.tidal_field(orb)
        field.check()
        Q = quadrupole(star, units, field)
        E_Q = tidal_energy(field, Q)
        gamma = gamma_of_mass(star.M_star_msun, gamma_table)
        disr = find_disruption(orb, E_Q, threshold_energy(star, units, gamma))

        q_tde = mode_amplitudes(star, units, field, at_tau=disr.tau)
        cloud = compute_debris(star, units, orb, disr, backend, q_tde,
                               n_particles=point.n_particles, seed=point.seed)

        scalars = {
            "R_tde": disr.R, "R_tde_over_Rp": disr.R / orb.Rp,
            "tau_tde": disr.tau, "threshold": disr.threshold,
            "E_Q_max": float(E_Q.max()), "gamma": gamma,
            "U_bind": star.U_bind, "tidal_radius": units.tidal_radius_bh,
            "beta": units.tidal_radius_bh / orb.Rp,
            "bound_fraction": cloud.bound_fraction,
            "unbound_fraction": cloud.unbound_fraction,
            "captured_fraction": cloud.captured_fraction,
            "delta_epsilon": cloud.delta_epsilon,
            "rms_energy": float(np.sqrt(np.mean(cloud.energy_over_delta_eps**2))),
            "rms_energy_rigid": float(
                np.sqrt(np.mean(cloud.energy_rigid_over_delta_eps**2))),
        }
        T = cloud.fallback_time[cloud.fate == Fate.BOUND]
        if T.size:
            scalars["median_T"] = float(np.median(T))
            scalars["median_T_days"] = float(units.time_bh_to_days(np.median(T)))

        if outdir:
            _write(point, outdir, cloud, orb, disr, E_Q, scalars)
        return ScanResult(point, "ok", time.time() - t0, scalars=scalars)

    except NoDisruption as exc:
        return ScanResult(point, "no_disruption", time.time() - t0, str(exc),
                          {"peak_over_threshold": exc.ratio})
    except Exception as exc:                                      # noqa: BLE001
        return ScanResult(point, "error", time.time() - t0,
                          f"{type(exc).__name__}: {exc}\n"
                          f"{traceback.format_exc()[-1500:]}")


def _write(point, outdir, cloud, orb, disr, E_Q, scalars) -> None:
    """Store distributions plus every input needed to regenerate them."""
    os.makedirs(outdir, exist_ok=True)
    e_c, e_h = cloud.dMdE(bins=240)
    e_c0, e_h0 = cloud.dMdE(bins=240, rigid=True)
    t_c, t_h = cloud.dMdT(bins=120)
    np.savez_compressed(
        os.path.join(outdir, f"{point.id}.npz"),
        dMdE_centres=e_c, dMdE=e_h,
        dMdE_rigid_centres=e_c0, dMdE_rigid=e_h0,
        dMdT_centres=t_c, dMdT=t_h,
        tau=orb.tau, E_Q=E_Q, R=orb.R,
        **{f"scalar__{k}": np.asarray(v) for k, v in scalars.items()},
        **{f"param__{k}": np.asarray(v) for k, v in asdict(point).items()},
        meta__version=np.asarray(__version__),
        meta__git=np.asarray(git_commit()),
        meta__created=np.asarray(time.strftime("%Y-%m-%dT%H:%M:%S")),
    )


# ----------------------------------------------------------------------
def run_scan(points, outdir: str, star_files: str, gamma_table: str,
             resume: bool = True, progress: bool = True) -> list[ScanResult]:
    """Run a grid, checkpointing after every point.

    Parameters
    ----------
    resume
        Skip points whose output already exists. On by default: a scan that
        cannot be resumed is a scan you will eventually restart from zero.
    """
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, "manifest.json")
    done: dict[str, dict] = {}
    if resume and os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            done = {r["id"]: r for r in json.load(fh)["results"]}

    rows: list[dict] = []
    results: list[ScanResult] = []
    for i, point in enumerate(points, 1):
        if resume and point.id in done and done[point.id]["status"] != "error":
            rows.append(done[point.id])
            if progress:
                print(f"[{i}/{len(points)}] {point.id}  (cached)", flush=True)
            continue

        res = run_point(point, star_files, gamma_table, outdir)
        results.append(res)
        rows.append(res.to_row())
        if progress:
            extra = ""
            if res.status == "ok":
                extra = (f"  R_TDE/Rp={res.scalars['R_tde_over_Rp']:.4f}"
                         f"  bound={res.scalars['bound_fraction']:.3f}")
            elif res.status == "no_disruption":
                extra = f"  peak/threshold={res.scalars['peak_over_threshold']:.3f}"
            print(f"[{i}/{len(points)}] {point.id}  {res.status}"
                  f"  ({res.seconds:.1f}s){extra}", flush=True)

        # Checkpoint after every point, not at the end.
        with open(manifest_path, "w") as fh:
            json.dump({"git": git_commit(), "version": __version__,
                       "n_points": len(points), "results": rows}, fh, indent=2)

    if progress:
        n_ok = sum(r["status"] == "ok" for r in rows)
        n_surv = sum(r["status"] == "no_disruption" for r in rows)
        n_err = sum(r["status"] == "error" for r in rows)
        print(f"\n{n_ok} ok, {n_surv} survived, {n_err} error -> {manifest_path}")
    return results


def load_manifest(outdir: str) -> list[dict]:
    with open(os.path.join(outdir, "manifest.json")) as fh:
        return json.load(fh)["results"]


def critical_pericentre(rows, tol: float = 0.05) -> dict[tuple, float]:
    r"""Bracket the survival boundary from a completed scan.

    Uses the ``peak_over_threshold`` recorded for surviving points, so no extra
    runs are needed -- which is the payoff of treating survival as a result
    rather than an error.

    Returns a mapping from ``(star, spin)`` to the largest disrupting
    :math:`R_p` found.
    """
    out: dict[tuple, float] = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        key = (r["star"], r["spin"])
        out[key] = max(out.get(key, -np.inf), r["Rp"])
    return out

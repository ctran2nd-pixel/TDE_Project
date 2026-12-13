#!/usr/bin/env python3
r"""Conservative retained-:math:`\ell=2` linear and cubic tides of a twin binary.

Both stars are MAMS1Msun.  The default is one strict-gate-passing p2 mode as a
lightweight numerical validation, not a converged physical tide; users choose
a mode set only after it passes the recorded second-order gate.  The models are
integrated from identical initial states:

* ``linear``  -- Part I: H = orbit + sum (p^2 + w^2 u^2)/2 + Q:E/2, Q = sum c U;
* ``cubic``   -- plus V3 = (1/6) sum k tr(UUU) and Q2 = sum beta STF(U U);
* ``quartic`` -- an explicit, exploratory direct retained-:math:`\ell=2` EOS
  closure only; it is never selected implicitly and does not include eliminated
  fast flows (their induced quadrupole/external-field terms are not implemented).

Two orbits, the set-ups of the reference package's examples:

* ``bound``     -- a = 7 R*, e = 0.4 (pericentre 4.2 R*), started at apocentre with the
  modes at rest, ``periods`` Kepler periods;
* ``encounter`` -- point-mass pericentre 4 R*, v_inf = 0.003 sqrt(G M / R*), from 25 R*,
  for 2.1 sqrt(R0^3 / G M_tot).

Inputs
------
GYRE l = 2 modes (``--star-dir``, default ``mesa_project/results/gyre_results/mams``)
and MESA's adiabatic dGamma1/dln rho (default
``mesa_project/mesa/mams/models/<star>/pulse_extras.dat``, override with ``--eos-path``).  MESA does
not provide Gamma1'', so a quartic run needs an explicit declared closure. The
couplings are matched once and cached
(``--couplings``, default ``<repo>/results/nonlinear_couplings/<star>_<modes>``).

Outputs (``--out``, default ``<repo>/results/nonlinear_twin_run_cubic_p2``)
------------------------------------------------------------------
``<scenario>_<model>.npz/.json``  bintides trajectories (``bintides.io.load``);
``summary.json``                  parameters, coupling record, software versions and,
                                  per run, energy budget, conservation and validity.

Units: G = Msun = Rsun = 1 (time unit 1592.86 s). Arrays: u, p (n_modes, 5) per state.

Run
---
    python scripts/nonlinear_twin_run/pipeline/twin_run.py --scenario bound --modes 2 --periods 0.1 --out /tmp/x
    python scripts/nonlinear_twin_run/pipeline/twin_run.py --models linear cubic quartic --quartic-closure mesa_d2gamma1_zero ...
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import h5py
import scipy

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bintides import (Binary, TidalBody, default_star_dir, load_star)   # noqa: E402
from bintides import __version__ as BINTIDES_VERSION                    # noqa: E402
from bintides.couplings import Couplings, archive_paths, archive_stem   # noqa: E402
from bintides.diagnostics import angular_momenta, energies              # noqa: E402
import pertde                                                          # noqa: E402
from bintides.evolve import evolve                                      # noqa: E402
from bintides.initial import eccentric, encounter                       # noqa: E402
from bintides.io import save                                            # noqa: E402
from bintides.nonlinear import nonlinearity_ratios                      # noqa: E402
from bintides.matching.build import (DEFAULT_GATE_FUNCTIONAL_TOL, DEFAULT_GATE_VARIATIONAL_TOL,
                                     build_couplings, matching_request)  # noqa: E402

MODELS = ("linear", "cubic")
MODEL_CHOICES = MODELS + ("quartic",)
SCENARIOS = ("bound", "encounter")
DEFAULT_RESULTS = REPO / "results" / "nonlinear_twin_run_cubic_p2"


@dataclass
class RunConfig:
    """Scientific parameters of one twin-binary comparison (code units unless stated)."""

    star: str = "MAMS1Msun"
    modes: tuple = (2,)                            # strict-gate validation example, not a converged tide
    star_dir: str = field(default_factory=default_star_dir)
    couplings: str = ""                            # archive stem; "" -> results/nonlinear_couplings/...
    eos_path: str = ""                             # '' -> mesa/mams/models/<star>/pulse_extras.dat
    quartic_closure: str | None = None
    gate_functional_tol: float = DEFAULT_GATE_FUNCTIONAL_TOL
    gate_variational_tol: float = DEFAULT_GATE_VARIATIONAL_TOL
    a_over_R: float = 7.0                          # bound orbit
    eccentricity: float = 0.4
    periods: float = 2.0
    rp_over_R: float = 4.0                         # encounter
    vinf_over_vesc_unit: float = 0.003             # v_inf / sqrt(G M / R*)
    R0_over_R: float = 25.0
    encounter_duration: float = 2.1                # in sqrt(R0^3 / G M_tot)
    rtol: float = 2e-10
    atol: float = 2e-13
    max_step_over_tdyn: float = 0.15               # step cap in sqrt(R*^3 / G M)
    samples: int = 2001
    validity_limit: float = 0.1                    # stop when max(|V3|, |V4|)/V2 exceeds this
    models: tuple = MODELS
    overwrite: bool = False                         # an explicit guard against mixing result sets
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not self.modes:
            raise ValueError("at least one mode is needed")
        if not (0 <= self.eccentricity < 1):
            raise ValueError(f"eccentricity must be in [0, 1), got {self.eccentricity}")
        if self.a_over_R * (1 - self.eccentricity) <= 2.0:
            raise ValueError("the bound orbit's pericentre is inside contact (2 R*)")
        if self.rp_over_R <= 2.0 or self.R0_over_R <= self.rp_over_R:
            raise ValueError("encounter needs 2 R* < rp < R0")
        if self.periods <= 0 or self.encounter_duration <= 0 or self.samples < 2:
            raise ValueError("durations must be positive and samples >= 2")
        unknown = set(self.models) - set(MODEL_CHOICES)
        if unknown:
            raise ValueError(f"unknown models {sorted(unknown)}; choose from {MODEL_CHOICES}")
        if "quartic" in self.models and self.quartic_closure is None:
            raise ValueError("quartic requires --quartic-closure; use the supported default linear cubic otherwise")
        if "quartic" not in self.models and self.quartic_closure is not None:
            raise ValueError("quartic_closure was supplied but quartic is not in models")
        if self.quartic_closure == "mesa_supplied_d2gamma1":
            raise ValueError("the CLI has no d2gamma1 array input; use the library API for mesa_supplied_d2gamma1")


# ----------------------------------------------------------------------
# stars, couplings, binaries
# ----------------------------------------------------------------------
def make_body(cfg: RunConfig) -> TidalBody:
    """The star with the retained modes, from the GYRE files in ``cfg.star_dir``."""
    return TidalBody.from_star(load_star(cfg.star, star_dir=cfg.star_dir), kind=list(cfg.modes))


def _mode_name(n: int) -> str:
    return "f" if n == 0 else (f"g{-n}" if n < 0 else f"p{n}")


def couplings_path(cfg: RunConfig) -> Path:
    """Archive stem of the couplings: ``cfg.couplings`` or ``results/nonlinear_couplings/<star>_<lo>-<hi>``.

    The default name assumes a contiguous range of orders; a gappy set needs ``--couplings``.
    """
    if cfg.couplings:
        return Path(cfg.couplings)
    lo, hi = min(cfg.modes), max(cfg.modes)
    if sorted(cfg.modes) != list(range(lo, hi + 1)):
        raise ValueError("a non-contiguous mode set needs an explicit couplings path")
    order_tag = "quartic-" + str(cfg.quartic_closure) if "quartic" in cfg.models else "cubic"
    return REPO / "results" / "nonlinear_couplings" / f"{cfg.star}_{_mode_name(lo)}-{_mode_name(hi)}_{order_tag}"


def _coupling_request(body: TidalBody, cfg: RunConfig) -> dict:
    eos = "fixed_gamma" if cfg.quartic_closure == "fixed_gamma" else "mesa"
    return matching_request(body, order=4 if "quartic" in cfg.models else 3, eos=eos,
                            eos_path=cfg.eos_path or None, quartic_closure=cfg.quartic_closure,
                            gate_functional_tol=cfg.gate_functional_tol,
                            gate_variational_tol=cfg.gate_variational_tol, eliminate=False)


def load_or_build_couplings(body: TidalBody, cfg: RunConfig, path: Path, verbose: bool = True) -> Couplings:
    """Load the matched couplings for ``body``, or match and save them (THEORY.md II.8-II.13)."""
    path = archive_stem(path)
    npz, meta = archive_paths(path)
    if npz.exists() != meta.exists():
        raise ValueError(f"incomplete coupling cache at {path}; choose a new --couplings destination rather than "
                         "overwriting the remaining file")
    if npz.exists():
        cached = Couplings.load(path, body=body)
        cached.check_sources(body)
        if cached.provenance.get("matching_request") != _coupling_request(body, cfg):
            raise ValueError("existing coupling cache does not match this construction request; "
                             "choose a new --couplings destination rather than overwriting it")
        return cached
    eos = "fixed_gamma" if cfg.quartic_closure == "fixed_gamma" else "mesa"
    couplings, gate = build_couplings(
        body, order=4 if "quartic" in cfg.models else 3, eos=eos, eos_path=cfg.eos_path or None,
        quartic_closure=cfg.quartic_closure, eliminate=False,
        gate_functional_tol=cfg.gate_functional_tol, gate_variational_tol=cfg.gate_variational_tol,
        verbose=verbose)
    couplings.save(path)
    return couplings


def make_binaries(body: TidalBody, couplings: Couplings | None = None, models=MODELS) -> dict:
    """Equal-mass twin binaries for the requested stellar models."""
    built = {"linear": Binary(body, body)}
    if set(models) == {"linear"}:
        return built
    if couplings is None:
        raise ValueError("nonlinear models require matched couplings")
    cubic = couplings.without_quartic()
    built["cubic"] = Binary(body, body, nonlinear=(cubic, cubic))
    if "quartic" in models:
        if not couplings.has_quartic:
            raise ValueError("quartic binary requested from cubic couplings")
        built["quartic"] = Binary(body, body, nonlinear=(couplings, couplings))
    return {m: built[m] for m in models}


# ----------------------------------------------------------------------
# initial states
# ----------------------------------------------------------------------
def scenario_initial_state(binary: Binary, cfg: RunConfig, scenario: str) -> tuple[np.ndarray, float]:
    """``(y0, t_end)``: the same orbit and modes at rest for every model."""
    R, M = float(binary.radii[0]), float(binary.masses[0])
    if scenario == "bound":
        a = cfg.a_over_R * R
        y0 = eccentric(binary, a, cfg.eccentricity, modes="zero")
        return y0, cfg.periods * 2 * np.pi * np.sqrt(a**3 / binary.total_mass)
    if scenario == "encounter":
        R0 = cfg.R0_over_R * R
        y0 = encounter(binary, cfg.rp_over_R * R, cfg.vinf_over_vesc_unit * np.sqrt(M / R), R0)
        return y0, cfg.encounter_duration * np.sqrt(R0**3 / binary.total_mass)
    raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")


# ----------------------------------------------------------------------
# runs and their diagnostics
# ----------------------------------------------------------------------
def validity_series(binary: Binary, traj) -> dict:
    """max over stars of |V3|/V2 and |V4|/V2, and the largest per-mode force ratio, per sample."""
    if binary.model is None:
        return {}
    u = binary.layout.unpack(traj.y)[2]
    eta3, eta4, force = [], [], []
    for k in range(u.shape[-1]):
        r = nonlinearity_ratios(binary.model, binary.omega, u[..., k])
        eta3.append(r["eta3"].max())
        eta4.append(r["eta4"].max())
        force.append(r["force_ratio"].max())
    return {"eta3": np.array(eta3), "eta4": np.array(eta4), "force_ratio": np.array(force)}


def run_model(binary: Binary, y0: np.ndarray, t_end: float, cfg: RunConfig, label: str):
    """Integrate one model; nonlinear runs stop at ``cfg.validity_limit``."""
    t_dyn = np.sqrt(float(binary.radii[0])**3 / float(binary.masses[0]))
    return evolve(binary, y0, t_end, samples=cfg.samples, rtol=cfg.rtol, atol=cfg.atol,
                  max_step=cfg.max_step_over_tdyn * t_dyn, label=label,
                  validity_limit=cfg.validity_limit if binary.model is not None else None)


def run_summary(binary: Binary, traj) -> dict:
    """Energy budget, conservation and validity of one trajectory (JSON-able)."""
    e = energies(binary, traj)
    J = angular_momenta(binary, traj).J_total
    sep = np.linalg.norm(traj.y[:3], axis=0)
    scale = abs(float(e.E_orb[0])) + float(np.max(np.abs(e.E_modes_total)))
    J0_norm = float(np.linalg.norm(J[:, 0]))
    J_scale = max(J0_norm, 1e-30)
    J_drift = float(np.max(np.linalg.norm(J - J[:, [0]], axis=0)) / J_scale)
    out = {"termination": traj.termination, "t_final": float(traj.t[-1]),
           "min_separation": float(sep.min()), "E_orb_initial": float(e.E_orb[0]),
           "E_orb_final": float(e.E_orb[-1]), "E_modes_final": float(e.E_modes_total[-1]),
           "E_modes_max": float(np.max(e.E_modes_total)),
           "H_drift_over_scale": float(np.max(np.abs(e.E_total - e.E_total[0])) / scale),
           "J_drift_over_J0": J_drift, "J0_norm": J0_norm,
           "pericentres": int(len(traj.pericentres.times)), "seconds": traj.solver["seconds"],
           "nfev": traj.solver["nfev"]}
    v = validity_series(binary, traj)
    if v:
        out.update(max_eta3=float(v["eta3"].max()), max_eta4=float(v["eta4"].max()),
                   max_force_ratio=float(v["force_ratio"].max()))
    return out


def run_comparison(cfg: RunConfig, out_dir: Path, scenarios=SCENARIOS, verbose: bool = True) -> dict:
    """Match (or load) couplings, integrate every model for every scenario, save everything."""
    cfg.validate()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not cfg.overwrite:
        raise FileExistsError(f"{out_dir} is nonempty; refuse to mix or overwrite runs. "
                               "Choose a fresh --out directory or set overwrite=True in the API.")
    out_dir.mkdir(parents=True, exist_ok=True)
    body = make_body(cfg)
    couplings = None
    cpath = None
    if set(cfg.models) != {"linear"}:
        cpath = couplings_path(cfg)
        couplings = load_or_build_couplings(body, cfg, cpath, verbose=verbose)
    binaries = make_binaries(body, couplings, cfg.models)
    coupling_summary = None if couplings is None else {"path": str(archive_stem(cpath).resolve()), "fingerprint": couplings.fingerprint,
                                                    "content_hash": couplings.content_hash, "parts": sorted(couplings.parts),
                                                    "matching_request": couplings.provenance.get("matching_request", {}),
                                                    "gate": couplings.provenance.get("gate", {}),
                                                    "eos": couplings.provenance.get("eos", {})}
    summary = {"config": asdict(cfg), "couplings": coupling_summary,
               "versions": {"bintides": BINTIDES_VERSION, "numpy": np.__version__,
                            "scipy": scipy.__version__, "h5py": h5py.__version__,
                            "pertde": pertde.__version__,
                            "python": platform.python_version()},
               "runs": {}}
    for scenario in scenarios:
        y0, t_end = scenario_initial_state(binaries[cfg.models[0]], cfg, scenario)
        for model, binary in binaries.items():
            started = time.time()
            traj = run_model(binary, y0, t_end, cfg, f"{scenario}_{model}")
            save(traj, out_dir / f"{scenario}_{model}", binary=binary)
            summary["runs"][f"{scenario}_{model}"] = run_summary(binary, traj)
            if verbose:
                s = summary["runs"][f"{scenario}_{model}"]
                print(f"{scenario:9s} {model:8s} {s['termination']:14s} t={s['t_final']:8.2f} "
                      f"E_modes_final={s['E_modes_final']:.4e} H drift={s['H_drift_over_scale']:.1e} "
                      f"J drift={s['J_drift_over_J0']:.1e} "
                      f"eta3={s.get('max_eta3', 0):.1e} eta4={s.get('max_eta4', 0):.1e} "
                      f"[{time.time() - started:.0f}s]", flush=True)
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", choices=SCENARIOS + ("both",), default="both")
    p.add_argument("--modes", type=int, nargs="+", default=[2])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--star-dir", default=default_star_dir())
    p.add_argument("--couplings", default="")
    p.add_argument("--eos-path", default="")
    p.add_argument("--quartic-closure", choices=("fixed_gamma", "mesa_d2gamma1_zero"), default=None)
    p.add_argument("--gate-functional-tol", type=float, default=DEFAULT_GATE_FUNCTIONAL_TOL)
    p.add_argument("--gate-variational-tol", type=float, default=DEFAULT_GATE_VARIATIONAL_TOL)
    p.add_argument("--periods", type=float, default=2.0)
    p.add_argument("--samples", type=int, default=2001)
    p.add_argument("--validity-limit", type=float, default=0.1)
    p.add_argument("--out", default=str(DEFAULT_RESULTS))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    cfg = RunConfig(modes=tuple(a.modes), models=tuple(a.models), star_dir=a.star_dir, couplings=a.couplings,
                    eos_path=a.eos_path, quartic_closure=a.quartic_closure,
                    gate_functional_tol=a.gate_functional_tol, gate_variational_tol=a.gate_variational_tol,
                    periods=a.periods, samples=a.samples, validity_limit=a.validity_limit,
                    overwrite=a.overwrite)
    run_comparison(cfg, Path(a.out), SCENARIOS if a.scenario == "both" else (a.scenario,))


if __name__ == "__main__":
    main()

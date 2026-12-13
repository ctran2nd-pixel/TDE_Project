#!/usr/bin/env python3
"""How close can a giant star pass a black hole before tides tear it apart?

This script runs the perTDE model (tidal_effect/pertde) on red-giant stars.
It is a thin layer: every physics step is a perTDE function. Read it in order.

  Section 1  The star       - a giant described by its l = 2 modes (frequency, coupling)
  Section 2  One encounter  - perTDE's own recipe (orbit -> tidal field -> response
                              -> absorbed energy -> threshold), as in pertde.scan.run_point
  Section 3  Scan           - try many pericentres; find where the star is just disrupted
  Section 4  Run and save   - all stars and both theories, written to a new folder
  Section 5  Command line

What this file adds to perTDE, and why (nothing else is new):
  * SpectralStar   perTDE's `Star` needs the eigenfunctions of every mode. For
                   the giants we only kept each mode's frequency omega_n and
                   coupling D_n^2/N_n, which is all the *energy* needs.
  * stellar_quadrupole  perTDE's `quadrupole` uses an N x N matrix over time
                   samples. Giants need ~10^4-10^5 samples and up to ~5000 modes,
                   which does not fit in memory, so the same sum is done with an FFT,
                   still using perTDE's `greens_function`.
  * time_grid      perTDE's default grid has a fixed step; the giants' fastest
                   modes need a finer one. perTDE's `orbit` accepts any grid.
Because only energies are computed, there is no debris or fallback here
(those need the eigenfunctions).

Inputs
  results/gyre_results/red_giant/<case>/modes.csv   one row per mode: omega, D2_over_N, ...
  mesa/red_giant/models/<case>/<case>.mesa          mass, radius, binding energy
  M-gamma.txt                                       disruption coefficient gamma vs mass

Example (from the repository root; the output folder must be new):
  python scripts/giant_pertde/pipeline/giant_pertde.py run \\
      --gamma-table /path/to/M-gamma.txt --output results/giant_pertde/my_run
  python scripts/giant_pertde/pipeline/giant_pertde.py plot \\
      --input results/giant_pertde/my_run --output results/giant_pertde/my_run_figure
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import optimize, signal

ROOT = Path(__file__).resolve().parents[3]                    # repository root
MODE_ROOT = ROOT / "results" / "gyre_results" / "red_giant"   # <case>/modes.csv
MODEL_ROOT = ROOT / "mesa" / "red_giant" / "models"           # <case>/<case>.mesa
PERTDE_ROOT = ROOT / "tidal_effect"                           # contains the pertde package

CASES = ("1M_10R", "8M_40R")                                  # stars used by default
NOMINAL_MASS_MSUN = {"1M_10R": 1.0, "8M_40R": 8.0, "5M_40R": 5.0}   # for the gamma table
GAMMA_MULTIPLIERS = (0.5, 1.0, 2.0)                           # show how gamma changes the answer


def import_pertde(root=PERTDE_ROOT):
    """Import perTDE from `root`. Returns (pertde, newtonian backend, kerr backend)."""
    root = Path(root).expanduser().resolve()
    if not (root / "pertde" / "__init__.py").is_file():
        raise FileNotFoundError(root / "pertde" / "__init__.py")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    pertde = importlib.import_module("pertde")
    if not Path(pertde.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f"pertde was imported from {pertde.__file__}, not from {root}")
    newtonian = importlib.import_module("pertde.backends.newtonian")
    kerr = importlib.import_module("pertde.backends.kerr")
    return pertde, newtonian, kerr


def sha256(path) -> str:
    """Checksum of a file, to record exactly which inputs a run used."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


# =============================================================================
# Section 1. The star
# =============================================================================

@dataclass(frozen=True)
class SpectralStar:
    """A star given only by its l = 2 modes.

    perTDE's functions accept this in place of `pertde.Star`: they only use
    `omega`, `overlap_ratio()`, `mode_indices()` and `U_bind`.

        name        e.g. "1M_10R"
        M_star_g    mass [g]
        R_star_cm   radius [cm]
        U_bind      binding energy |U| [G M^2 / R]
        omega       mode frequencies [sqrt(G M / R^3)], one per mode
        D2_over_N   tidal coupling D_n^2 / N_n, one per mode
    """
    name: str
    M_star_g: float
    R_star_cm: float
    U_bind: float
    omega: np.ndarray
    D2_over_N: np.ndarray

    @property
    def n_modes(self) -> int:
        return len(self.omega)

    def mode_indices(self, kind="all"):
        if kind != "all":
            raise ValueError("Only the sum over all modes is supported")
        return np.arange(self.n_modes)

    def overlap_ratio(self):
        return self.D2_over_N


def mesa_structure(model_path) -> dict:
    """Mass, radius and binding energy from a MESA model in GYRE format (version 101).

    Header: n_points, M [g], R [cm], L, 101. Rows: column 1 = r, 2 = M_r, 6 = rho.
    With x = r/R, m = M_r/M and rho in units of M/R^3, the binding energy is
        |U| = integral_0^1 4 pi x rho m dx      [G M^2 / R]
    (the same formula as pertde.Star).
    """
    with Path(model_path).open() as stream:
        header = next(stream).split()
        table = np.loadtxt(stream)
    if len(header) != 5 or header[4] != "101":
        raise ValueError(f"{model_path}: not a GYRE-format (101) MESA model")
    mass_g = float(header[1])
    radius_cm = float(header[2])
    x = table[:, 1] / radius_cm
    m = table[:, 2] / mass_g
    rho = table[:, 6] * radius_cm**3 / mass_g
    binding_energy = float(np.trapezoid(4 * math.pi * x * rho * m, x))
    return {"M_star_g": mass_g, "R_star_cm": radius_cm, "U_bind": binding_energy}


def load_star(case, mode_root=MODE_ROOT, model_root=MODEL_ROOT):
    """Read one star: modes from <case>/modes.csv, structure from <case>.mesa.

    modes.json, next to modes.csv, records the checksums of both files; we
    check them so a changed table or model is never used by mistake.
    Returns (SpectralStar, record), where the record is saved with the results.
    """
    folder = Path(mode_root).expanduser().resolve() / case
    model = Path(model_root).expanduser().resolve() / case / f"{case}.mesa"
    description = json.loads((folder / "modes.json").read_text())
    if sha256(folder / "modes.csv") != description["modes_sha256"]:
        raise ValueError(f"{folder / 'modes.csv'} changed since it was exported")
    if sha256(model) != description["model_sha256"]:
        raise ValueError(f"{model} is not the model these modes were computed from")

    with (folder / "modes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    omega = np.array([float(row["omega"]) for row in rows])
    d2_over_n = np.array([float(row["D2_over_N"]) for row in rows])
    if np.any(np.diff(omega) <= 0) or np.any(d2_over_n < 0):
        raise ValueError(f"{folder / 'modes.csv'}: frequencies must increase and D2/N must be >= 0")

    structure = mesa_structure(model)
    star = SpectralStar(case, structure["M_star_g"], structure["R_star_cm"], structure["U_bind"],
                        omega, d2_over_n)
    record = {**structure, "count": star.n_modes, "omega_min": float(omega.min()),
              "omega_max": float(omega.max()), "D2_over_N_method": description["D2_over_N_method"],
              "modes_sha256": description["modes_sha256"], "model_sha256": description["model_sha256"]}
    return star, record


# =============================================================================
# Section 2. One encounter (one pericentre Rp)
#
# Units: G = c = M_BH = 1 (lengths in G M_BH/c^2, times in G M_BH/c^3).
# tau = time, 0 at pericentre. omega_p = orbital angular frequency at pericentre.
# =============================================================================

def time_grid(star, units, Rp, newtonian, span, max_dkappa, max_omega_dt, max_samples):
    """Uniform times -span/omega_p <= tau <= span/omega_p (odd count, so tau = 0 is included).

    The step dtau satisfies   omega_p * dtau <= max_dkappa     (resolves the orbit)
                       and    omega_max * dtau <= max_omega_dt (resolves the fastest mode).
    Raises instead of silently coarsening if more than `max_samples` points are needed.
    """
    omega_p = float(newtonian.pericentre_frequency(Rp, units.mass_ratio))
    omega_max = float(np.max(units.gyre_omega_to_bh(star.omega)))
    step_kappa = min(max_dkappa, max_omega_dt * omega_p / omega_max)
    n_samples = 2 * math.ceil(span / step_kappa) + 1
    if n_samples > max_samples:
        raise ValueError(f"Time grid requires {n_samples} samples, above max_samples={max_samples}; "
                         "no coarsening was applied")
    tau = np.linspace(-span / omega_p, span / omega_p, n_samples)
    info = {"samples": n_samples, "dkappa": float(2 * span / (n_samples - 1)),
            "omega_max_dt": float(omega_max * (tau[1] - tau[0])), "omega_p": omega_p}
    return tau, info


def stellar_quadrupole(star, units, field, pertde, mode_chunk=32):
    """The star's quadrupole response Q_ij(tau): same result as pertde.quadrupole, via FFT.

        Q_ij(tau) = - integral_{tau_0}^{tau} G(tau - t) E_ij(t) dt,
        G(t) = (16 pi/15) q Rhat^2 sum_n (D_n^2/N_n) sin(omega_n t)/omega_n   (pertde.greens_function)

    Trapezoid rule on the uniform grid: the first sample gets weight 1/2, and
    the last one drops out because G(0) = 0. pertde.greens_function is called
    on `mode_chunk` modes at a time to limit memory.
    """
    tau = np.asarray(field.orbit.tau, dtype=float)
    dtau = float(tau[1] - tau[0])
    lag = tau - tau[0]

    green = np.zeros(len(tau))
    for start in range(0, star.n_modes, mode_chunk):
        chunk = SpectralStar(star.name, star.M_star_g, star.R_star_cm, star.U_bind,
                             star.omega[start:start + mode_chunk], star.D2_over_N[start:start + mode_chunk])
        green += pertde.greens_function(chunk, units)(lag)
    green[0] = 0.0                                   # G(0) = 0 exactly

    quadrupole = np.zeros_like(field.E)
    for a, b in pertde.COMPONENTS:                   # xx, yy, zz, xy (the tensor is symmetric)
        tide = np.array(field.E[a, b], copy=True)
        tide[0] *= 0.5                               # trapezoid weight of the first sample
        response = -dtau * signal.fftconvolve(green, tide, mode="full")[:len(tau)]
        response[0] = 0.0
        quadrupole[a, b] = response
        quadrupole[b, a] = response
    return quadrupole


def encounter(star, units, theory, Rp, gamma, modules, controls, return_curves=False):
    """Peak absorbed energy for one parabolic orbit, compared with the threshold gamma |U|.

    Follows pertde.scan.run_point:
        orbit -> tidal field -> quadrupole -> tidal energy E_Q(tau)
        -> threshold gamma |U| -> first crossing (pertde.find_disruption)
    theory = "newtonian", or "schwarzschild" (pertde's Kerr backend with spin 0).
    peak_ratio = max E_Q / (gamma |U|) > 1 means the star is disrupted.
    """
    pertde, newtonian, kerr = modules
    if theory == "schwarzschild" and Rp <= 4:
        raise ValueError("A parabolic Schwarzschild orbit plunges for Rp <= 4 GM/c^2")
    backend = newtonian if theory == "newtonian" else kerr

    tau, grid = time_grid(star, units, Rp, newtonian, **controls)
    orbit = backend.orbit(Rp, spin=0.0, energy=1.0, carter=0.0, mass_ratio=units.mass_ratio, tau=tau)
    field = backend.tidal_field(orbit)
    field.check()                                    # symmetric and traceless
    energy = pertde.tidal_energy(field, stellar_quadrupole(star, units, field, pertde))
    threshold = pertde.threshold_energy(star, units, gamma)

    peak_index = int(np.argmax(energy))
    peak = float(energy[peak_index])
    first_crossing = None
    if peak > threshold:
        disruption = pertde.find_disruption(orbit, energy, threshold)
        first_crossing = {"tau": disruption.tau, "R_bh": disruption.R}

    result = {
        "Rp_bh": float(Rp),
        "Rp_over_rt": float(Rp / units.tidal_radius_bh),
        "peak_energy_bh": peak,
        "threshold_energy_bh": threshold,
        "peak_ratio": peak / threshold,
        "peak_tau": float(tau[peak_index]),
        "peak_R_over_rt": float(orbit.R[peak_index] / units.tidal_radius_bh),
        "peak_at_window_edge": peak_index in (0, len(tau) - 1),
        "first_crossing": first_crossing,
        "grid": grid,
    }
    if return_curves:
        return result, {"tau": tau, "R_bh": orbit.R, "tidal_energy_bh": energy}
    return result


# =============================================================================
# Section 3. Scan pericentres and find the critical one
# =============================================================================

def largest_crossing(scan_x, scan_ratios, target, ratio_at, xtol):
    """Largest x where ratio(x) crosses `target`, refined with Brent's method.

    Closer passages disrupt more, so the critical pericentre is the outermost
    crossing. Returns {"root", "bracket"}, or None if there is no crossing or the
    outermost scan point still disrupts (the answer then lies beyond the scan).
    """
    above = np.asarray(scan_ratios, dtype=float) - target
    if above[-1] >= 0:
        return None
    sign_changes = [i for i in range(len(above) - 1) if above[i] * above[i + 1] < 0]
    if not sign_changes:
        return None
    i = sign_changes[-1]
    low, high = float(scan_x[i]), float(scan_x[i + 1])
    root = optimize.brentq(lambda x: ratio_at(float(x)) - target, low, high, xtol=xtol, rtol=1e-10)
    return {"root": float(root), "bracket": [low, high]}


def scan_star(star, units, theory, gamma, modules, settings):
    """Critical pericentre of one star for one theory.

      1. peak_ratio at n_rp pericentres, log-spaced in Rp/r_t   (r_t = tidal radius)
      2. the outermost crossing of peak_ratio = 1 (and = 0.5, 2 for gamma x 2, x 0.5)
      3. at the critical pericentre, halve the time step and double the time window:
         the peak energy must change by less than convergence_rtol.
    Returns (report, curves at the critical pericentre or None).
    """
    controls = {"span": settings.span, "max_dkappa": settings.max_dkappa,
                "max_omega_dt": settings.max_omega_dt, "max_samples": settings.max_samples}

    lower = settings.rp_min
    if theory == "schwarzschild":                    # stay outside the plunge limit Rp = 4
        lower = max(lower, float(np.nextafter(4.0 / units.tidal_radius_bh, math.inf)))
    if not 0 < lower < settings.rp_max:
        raise ValueError(f"Empty scan interval {lower} ... {settings.rp_max} (Rp / r_t)")
    scan_x = np.geomspace(lower, settings.rp_max, settings.n_rp)

    results = {}                                     # Rp/r_t -> encounter result

    def ratio_at(x):
        if x not in results:
            results[x] = encounter(star, units, theory, x * units.tidal_radius_bh, gamma, modules, controls)
            print(f"{star.name} {theory} Rp/rt={x:.8g} peak/gammaU={results[x]['peak_ratio']:.8g}", flush=True)
        return results[x]["peak_ratio"]

    # 1. coarse scan
    scan_ratios = [ratio_at(float(x)) for x in scan_x]

    # 2. critical pericentre for each gamma multiplier
    sensitivity = {}
    for multiplier in GAMMA_MULTIPLIERS:
        crossing = largest_crossing(scan_x, scan_ratios, multiplier, ratio_at, settings.root_xtol)
        sensitivity[str(multiplier)] = {"largest_observed_crossing": crossing}

    # 3. time-resolution checks at the nominal critical pericentre
    critical = sensitivity["1.0"]["largest_observed_crossing"]
    convergence = None
    curves = None
    if critical is not None:
        Rp = critical["root"] * units.tidal_radius_bh
        baseline, curves = encounter(star, units, theory, Rp, gamma, modules, controls, return_curves=True)
        finer = encounter(star, units, theory, Rp, gamma, modules,
                          {**controls, "max_dkappa": controls["max_dkappa"] / 2,
                           "max_omega_dt": controls["max_omega_dt"] / 2})
        longer = encounter(star, units, theory, Rp, gamma, modules, {**controls, "span": controls["span"] * 2})
        finer_change = abs(finer["peak_ratio"] - baseline["peak_ratio"]) / finer["peak_ratio"]
        longer_change = abs(longer["peak_ratio"] - baseline["peak_ratio"]) / longer["peak_ratio"]
        passed = (finer_change <= settings.convergence_rtol and longer_change <= settings.convergence_rtol
                  and not any(r["peak_at_window_edge"] for r in (baseline, finer, longer)))
        # The nearest disrupting pericentre evaluated below the root: where along
        # the orbit is the threshold first crossed (R_TDE, different from Rp)?
        inside = [x for x in results if critical["bracket"][0] <= x < critical["root"] and results[x]["peak_ratio"] > 1]
        nearby = {"Rp_over_rt": max(inside), **results[max(inside)]} if inside else None
        convergence = {"baseline": baseline, "half_step": finer, "double_span": longer,
                       "half_step_relative_peak_difference": finer_change,
                       "double_span_relative_peak_difference": longer_change,
                       "relative_tolerance": settings.convergence_rtol, "passed": bool(passed),
                       "disrupting_bracket_sample": nearby}

    report = {"case": star.name, "theory": theory, "gamma": gamma,
              "scan": [lower, settings.rp_max], "initial_points": [float(x) for x in scan_x],
              "evaluations": [results[x] for x in sorted(results)],
              "sensitivity": sensitivity, "convergence": convergence,
              "warning": "Quadrupole-only, finite mode band; gamma is calibrated on main-sequence stars."}
    return report, curves


# =============================================================================
# Section 4. Run all stars and theories, save the results
# =============================================================================

def run(settings) -> dict:
    """Scan every requested star and theory; write everything to settings.output (a new folder)."""
    modules = import_pertde(settings.pertde_root)
    pertde = modules[0]
    gamma_table = Path(settings.gamma_table).expanduser().resolve()
    output = Path(settings.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)       # never overwrite an earlier run

    manifest = {"state": "running",
                "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(settings).items()},
                "stars": {}, "gamma_nominal": {}, "runs": [],
                "inputs": {"gamma_table_sha256": sha256(gamma_table), "script_sha256": sha256(__file__),
                           "pertde_version": pertde.__version__, "numpy": np.__version__}}
    try:
        for case in settings.cases:
            star, record = load_star(case, settings.modes, settings.model_root)
            units = pertde.UnitSystem(settings.mbh, star.M_star_g, star.R_star_cm)
            gamma = float(pertde.gamma_of_mass(NOMINAL_MASS_MSUN[case], str(gamma_table)))
            manifest["stars"][case] = {**record, "tidal_radius_bh": units.tidal_radius_bh}
            manifest["gamma_nominal"][case] = gamma

            for theory in settings.theories:
                report, curves = scan_star(star, units, theory, gamma, modules, settings)
                name = f"{case}_{theory}"
                save_json(output / f"{name}.json", report)
                if curves is not None:
                    np.savez_compressed(output / f"{name}_critical.npz", **curves)
                manifest["runs"].append({"case": case, "theory": theory, "report": f"{name}.json"})
                save_json(output / "manifest.json", manifest)
        manifest["state"] = "completed_exploratory"
    except Exception as error:
        manifest["state"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(output / "manifest.json", manifest)
    return manifest


# =============================================================================
# Section 5. Command line
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    scan = commands.add_parser("run", help="scan pericentres and find the critical one")
    scan.add_argument("--gamma-table", type=Path, required=True, help="M-gamma.txt (gamma vs stellar mass)")
    scan.add_argument("--output", type=Path, required=True, help="new folder for the results")
    scan.add_argument("--cases", nargs="+", default=list(CASES), choices=sorted(NOMINAL_MASS_MSUN))
    scan.add_argument("--theories", nargs="+", default=["newtonian", "schwarzschild"],
                      choices=["newtonian", "schwarzschild"])
    scan.add_argument("--mbh", type=float, default=1e6, help="black-hole mass [Msun]")
    scan.add_argument("--rp-min", type=float, default=0.05, help="smallest Rp / r_t scanned")
    scan.add_argument("--rp-max", type=float, default=1.0, help="largest Rp / r_t scanned")
    scan.add_argument("--n-rp", type=int, default=24, help="number of scan points (log-spaced)")
    scan.add_argument("--span", type=float, default=96.0, help="time window, |omega_p tau| <= span")
    scan.add_argument("--max-dkappa", type=float, default=0.01, help="largest omega_p * dtau")
    scan.add_argument("--max-omega-dt", type=float, default=0.1, help="largest omega_max * dtau")
    scan.add_argument("--max-samples", type=int, default=200001, help="refuse grids with more samples")
    scan.add_argument("--root-xtol", type=float, default=2e-5, help="tolerance on the critical Rp / r_t")
    scan.add_argument("--convergence-rtol", type=float, default=1e-3, help="allowed change in the time checks")
    scan.add_argument("--modes", type=Path, default=MODE_ROOT, help="folder with <case>/modes.csv")
    scan.add_argument("--model-root", type=Path, default=MODEL_ROOT, help="folder with <case>/<case>.mesa")
    scan.add_argument("--pertde-root", type=Path, default=PERTDE_ROOT, help="folder containing pertde/")

    plot = commands.add_parser("plot", help="figure of max E_Q / (gamma |U|) versus Rp / r_t")
    plot.add_argument("--input", nargs="+", type=Path, required=True, help="result folder(s) from `run`")
    plot.add_argument("--output", type=Path, required=True, help="new folder for caption and metadata")
    plot.add_argument("--figure-dir", type=Path, default=ROOT / "figures" / "giant_tde", help="where PNG/PDF go")

    export = commands.add_parser("export-modes", help="rebuild <case>/modes.csv from the raw GYRE runs")
    export.add_argument("--output", type=Path, default=MODE_ROOT)

    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "plot":
        from giant_plot import plot_scan
        print("Figures:", plot_scan(args.input, args.output, args.figure_dir))
    else:
        from export_modes import export_mode_tables
        for path in export_mode_tables(args.output):
            print("Wrote", path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

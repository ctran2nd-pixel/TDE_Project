#!/usr/bin/env python3
"""Run the nonlinear modal encounter for the 1 Msun, 10 Rsun MESA red giant.

Run from the modal_polytrope project directory:
    python run_red_giant.py [ngrav=64] [--noSG]

This deliberately runs the nonlinear-from-early-infall reference branch (B),
plus the linear solution used to estimate the disruption-threshold crossing.
The original polytropic run_poly.py and its outputs are not modified.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from modal.modes import Background
from modal.engine import ModalModel
from modal.orbit import Orbit, TMIN
from modal.linear_stage import linear_run
from modal.run import nonlinear_run

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
HOME = Path.home()

# Use the exact format-101 input model from the GYRE run that generated the modes.
GYRE_MODEL = HOME / (
    "mesa_tutorial/mesa-gyre-oscillations/results/run_gyre/"
    "rgb_clean/rgb_1m_z0p0142_10r/nonradial/input_model.mesa"
)

BASIS_FILE = HERE.parent / "basis_1M10R_red_giant.pkl"
OUTPUT_DIR = HERE / "red_giant_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Encounter configuration -- initially match run_poly.py
# -----------------------------------------------------------------------------
BETA = 1.0
GAMMA = 0.3407  # inherited from the n=1.5 polytrope; not yet RG-calibrated
NGRAV_DEFAULT = 64
T_PRE_SOLAR_EQ_MIN = 90.0
T_POST_SOLAR_EQ_MIN = 70.0
SAVE_STEP_SOLAR_EQ_MIN = 3.5

MSUN_G = 1.9884098707e33
RSUN_CM = 6.957e10


def main() -> None:
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    ngrav = int(args[0]) if args else NGRAV_DEFAULT
    no_sg = "--noSG" in sys.argv

    t0 = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - t0:7.1f} s] {message}", flush=True)

    if not GYRE_MODEL.is_file():
        raise FileNotFoundError(f"GYRE input model not found: {GYRE_MODEL}")
    if not BASIS_FILE.is_file():
        raise FileNotFoundError(
            f"Red-giant basis not found: {BASIS_FILE}\n"
            "Build basis_1M10R_red_giant.pkl first."
        )

    # Load the exact format-101 model used by the GYRE run that generated the modes.
    bg = Background.from_mesa(str(GYRE_MODEL), name="1M_10R_GYRE")

    with BASIS_FILE.open("rb") as stream:
        basis_payload = pickle.load(stream)
    basis = basis_payload["basis"]

    basis_background = basis_payload.get("background")
    if basis_background is not None and basis_background != bg.name:
        raise ValueError(
            f"Basis background is {basis_background!r}, but loaded background is {bg.name!r}."
        )

    if len(basis) == 0:
        raise ValueError("The loaded modal basis is empty.")

    # The Background stores M=R=G=1 stellar units. Its binding energy is
    # |U|/(G M_star^2/R_star), directly comparable to the modal energy El.
    u_bind = float(bg.U_bind)
    if not np.isfinite(u_bind) or u_bind <= 0:
        raise ValueError(f"Invalid dimensionless binding energy: {u_bind}")

    star_mass_msun = bg.M_g / MSUN_G
    star_radius_rsun = bg.R_cm / RSUN_CM
    # Dynamical time for this star, in minutes. TMIN is the solar-star value.
    tstar_min = TMIN * star_radius_rsun**1.5 / np.sqrt(star_mass_msun)

    modal_model = ModalModel(bg, basis, ngrav=ngrav)
    omega2 = np.asarray([field.omega**2 for field in basis.fields], dtype=float)
    orbit = Orbit(BETA)

    log(f"background: {bg.name}")
    log(f"M_star={star_mass_msun:.8f} Msun; R_star={star_radius_rsun:.8f} Rsun")
    log(f"t_star={tstar_min:.6g} min; U_bind={u_bind:.8g} (G M^2/R units)")
    log(f"basis fields={len(basis)}; ngrav={ngrav}; max |F0|={np.abs(modal_model.F0).max():.3e}")

    # Keep the same dimensionless encounter window as run_poly.py. For a red giant,
    # physical minutes are obtained by multiplying dimensionless time by tstar_min.
    t_far = orbit.time_at_radius(10.0 * orbit.rt)
    t_post = T_POST_SOLAR_EQ_MIN / TMIN
    t_pre = -T_PRE_SOLAR_EQ_MIN / TMIN

    # Linear solution: (i) threshold-crossing diagnostic and (ii) initial state for B.
    tl, cl, cdl, energy_linear = linear_run(
        modal_model, orbit, omega2, t_far, t_post, n_out=6001
    )

    threshold = GAMMA * u_bind
    crossings = np.flatnonzero(np.asarray(energy_linear) >= threshold)
    if len(crossings):
        i_cross = int(crossings[0])
        if i_cross == 0:
            t_tde = float(tl[0])
        else:
            e0 = float(energy_linear[i_cross - 1])
            e1 = float(energy_linear[i_cross])
            fraction = (threshold - e0) / (e1 - e0)
            t_tde = float(tl[i_cross - 1] + fraction * (tl[i_cross] - tl[i_cross - 1]))
        log(
            f"threshold crossing t_TDE={t_tde * tstar_min:.3f} min "
            f"({t_tde * tstar_min / 1440.0:.5f} d after pericentre)"
        )
    else:
        t_tde = float("nan")
        log(
            f"WARNING: linear energy never reached gamma*U_bind={threshold:.6g}; "
            f"max(E/U_bind)={np.max(energy_linear) / u_bind:.5g}."
        )

    # Save outputs every 3.5 solar-equivalent minutes in dimensionless time,
    # matching the sampling resolution of the polytropic reference calculation.
    save_minutes = np.arange(
        0.0, T_POST_SOLAR_EQ_MIN + 0.5 * SAVE_STEP_SOLAR_EQ_MIN,
        SAVE_STEP_SOLAR_EQ_MIN,
    )
    save_t = save_minutes / TMIN

    # Reference run B: nonlinear evolution from -90 solar-equivalent minutes.
    _, c_start, cd_start, _ = linear_run(
        modal_model, orbit, omega2, t_far, t_pre, n_out=2
    )
    log("starting run B: nonlinear evolution from early infall")
    save_t_b = np.unique(np.concatenate(([0.0], save_t)))
    print("\n========== NONLINEAR INITIAL-STATE DIAGNOSTICS ==========")

    for name, arr in [
        ("c_start", c_start[-1]),
        ("cd_start", cd_start[-1]),
    ]:
        arr = np.asarray(arr)
        print(f"\n{name}")
        print("Shape:", arr.shape)
        print("All finite:", np.isfinite(arr).all())
        print("Maximum absolute value:", np.max(np.abs(arr)))
    
        if not np.isfinite(arr).all():
            print("Invalid indices:", np.where(~np.isfinite(arr)))
    
    print("\n=========================================================")
    run_b = nonlinear_run(
        modal_model,
        orbit,
        c_start[-1],
        cd_start[-1],
        t_pre,
        t_post,
        save_t_b,
        log=log,
    )

    results = {
        "model": "1M_10R_GYRE",
        "beta": BETA,
        "gamma": GAMMA,
        "gamma_note": "Inherited from the n=1.5 polytropic test; recalibrate/test sensitivity for the red giant.",
        "ngrav": ngrav,
        "t_TDE": t_tde,
        "U_bind": u_bind,
        "M_star_g": float(bg.M_g),
        "R_star_cm": float(bg.R_cm),
        "M_star_msun": float(star_mass_msun),
        "R_star_rsun": float(star_radius_rsun),
        "t_star_min": float(tstar_min),
        "linear": {"t": tl, "c": cl, "cd": cdl, "E": energy_linear},
        "B": run_b,
        "basis_file": str(BASIS_FILE),
        "gyre_model": str(GYRE_MODEL),
    }

    if no_sg:
        j_peri = int(np.argmin(np.abs(np.asarray(run_b["t"]))))
        log("starting optional run D: self-gravity switched off at pericentre")
        results["D"] = nonlinear_run(
            modal_model,
            orbit,
            run_b["c"][j_peri],
            run_b["cd"][j_peri],
            0.0,
            t_post,
            save_t,
            selfgrav_off_at=0.0,
            log=log,
        )

    output_pickle = OUTPUT_DIR / f"runs_red_giant_g{ngrav}.pkl"
    with output_pickle.open("wb") as stream:
        pickle.dump(results, stream)

    metadata = {
        "model": results["model"],
        "beta": BETA,
        "gamma": GAMMA,
        "gamma_calibration_warning": results["gamma_note"],
        "ngrav": ngrav,
        "M_star_msun": star_mass_msun,
        "R_star_rsun": star_radius_rsun,
        "t_star_min": tstar_min,
        "U_bind_dimensionless": u_bind,
        "t_TDE_dimensionless": None if not np.isfinite(t_tde) else t_tde,
        "t_TDE_physical_min": None if not np.isfinite(t_tde) else t_tde * tstar_min,
        "basis_file": str(BASIS_FILE),
        "gyre_model": str(GYRE_MODEL),
        "results_pickle": str(output_pickle),
    }
    (OUTPUT_DIR / f"run_metadata_g{ngrav}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    log(f"saved: {output_pickle}")
    log("red-giant modal evolution complete")


if __name__ == "__main__":
    main()

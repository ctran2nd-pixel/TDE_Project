#!/usr/bin/env python3
"""Plot the pericentre debris-energy distribution and Keplerian fallback rate.

Run after run_red_giant.py:
    python plot_red_giant.py [ngrav=64] [--mbh 1e6] [--npow 18]

The plotting follows the EnergySampler interface used by the existing analyze.py:
    eps_norm = EnergySampler.eps(Orbit(t), c, cd)
where eps_norm is interpreted as epsilon / Delta-epsilon. For beta=1, the
classical tidal spread Delta-epsilon = G M_BH^(1/3) M_star^(2/3) / R_star.
Verify this normalization against modal/run.py before treating the physical axes
as publication-ready.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from modal.modes import Background
from modal.orbit import Orbit
from modal.run import EnergySampler

HERE = Path(__file__).resolve().parent
HOME = Path.home()
GYRE_MODEL = HOME / (
    "mesa_tutorial/mesa-gyre-oscillations/results/run_gyre/"
    "rgb_clean/rgb_1m_z0p0142_10r/nonradial/input_model.mesa"
)
BASIS_FILE = HERE / "basis_1M10R_red_giant.pkl"
RESULTS_DIR = HERE / "red_giant_results"

G_CGS = 6.67430e-8
MSUN_G = 1.9884098707e33
RSUN_CM = 6.957e10
YEAR_S = 365.25 * 24.0 * 3600.0
DAY_S = 24.0 * 3600.0
BETA = 1.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("ngrav", nargs="?", type=int, default=64)
    parser.add_argument("--mbh", type=float, default=1.0e6, help="black-hole mass in solar masses")
    parser.add_argument("--npow", type=int, default=18, help="EnergySampler sampling resolution")
    return parser.parse_args()


def main():
    args = parse_args()
    run_file = RESULTS_DIR / f"runs_red_giant_g{args.ngrav}.pkl"
    if not run_file.is_file():
        raise FileNotFoundError(f"Run file not found: {run_file}; run run_red_giant.py first.")
    if not GYRE_MODEL.is_file() or not BASIS_FILE.is_file():
        raise FileNotFoundError("Missing GYRE background model or red-giant basis pickle.")

    with run_file.open("rb") as stream:
        results = pickle.load(stream)
    with BASIS_FILE.open("rb") as stream:
        basis_payload = pickle.load(stream)

    bg = Background.from_mesa(str(GYRE_MODEL), name="1M_10R_GYRE")
    basis = basis_payload["basis"]
    orbit = Orbit(BETA)
    sampler = EnergySampler(bg, basis, npow=args.npow)

    run_b = results["B"]
    t_values = np.asarray(run_b["t"], dtype=float)
    # Freeze the energy assignment at pericentre: this makes the Kepler return-time
    # origin correspond to the encounter's pericentre passage.
    i_peri = int(np.argmin(np.abs(t_values)))
    t_peri = float(t_values[i_peri])
    c_peri = np.asarray(run_b["c"][i_peri])
    cd_peri = np.asarray(run_b["cd"][i_peri])

    orbit_state = orbit(t_peri)
    eps_norm = np.asarray(sampler.eps(orbit_state, c_peri, cd_peri), dtype=float).reshape(-1)
    eps_norm = eps_norm[np.isfinite(eps_norm)]
    if eps_norm.size < 100:
        raise RuntimeError(f"Too few finite debris-energy samples: {eps_norm.size}")

    mstar_g = float(bg.M_g)
    rstar_cm = float(bg.R_cm)
    mstar_msun = mstar_g / MSUN_G
    mbh_g = args.mbh * MSUN_G

    # Classical frozen-in tidal spread. For beta=1, R_p=R_t, so the usual
    # pericentre and tidal-radius freeze-in scales coincide.
    delta_epsilon = G_CGS * mbh_g ** (1.0 / 3.0) * mstar_g ** (2.0 / 3.0) / rstar_cm
    eps_phys = eps_norm * delta_epsilon  # erg/g

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Debris energy distribution: dM/dE, with equal mass per sampler point.
    # ------------------------------------------------------------------
    n_sample = eps_phys.size
    sample_mass_msun = mstar_msun / n_sample
    e_lo = min(float(np.min(eps_phys)), -1.5 * delta_epsilon)
    e_hi = max(float(np.max(eps_phys)), 1.5 * delta_epsilon)
    energy_edges = np.linspace(e_lo, e_hi, 161)
    mass_per_bin, _ = np.histogram(
        eps_phys,
        bins=energy_edges,
        weights=np.full(n_sample, sample_mass_msun),
    )
    dmdE = mass_per_bin / np.diff(energy_edges)  # Msun / (erg g^-1)
    energy_centers = 0.5 * (energy_edges[:-1] + energy_edges[1:])

    # Plot x in units of 1e17 erg/g and y as dM/d(E/1e17 erg/g).
    energy_unit = 1.0e17
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.plot(energy_centers / energy_unit, dmdE * energy_unit, lw=2.2)
    ax.axvline(0.0, color="black", lw=1.0, alpha=0.6)
    ax.set_xlabel(r"Specific debris energy, $\epsilon$ [$10^{17}\,\mathrm{erg\,g^{-1}}$]")
    ax.set_ylabel(r"$dM/d(\epsilon/10^{17})$ [$M_\odot$]")
    ax.set_title(r"Red-giant debris energy distribution at pericentre")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    energy_png = RESULTS_DIR / f"debris_energy_distribution_g{args.ngrav}.png"
    fig.savefig(energy_png, dpi=220)
    plt.close(fig)

    energy_csv = RESULTS_DIR / f"debris_energy_distribution_g{args.ngrav}.csv"
    np.savetxt(
        energy_csv,
        np.column_stack((energy_centers, dmdE, mass_per_bin)),
        delimiter=",",
        header="epsilon_erg_per_g,dM_dE_Msun_per_(erg_per_g),mass_in_bin_Msun",
        comments="",
    )

    # ------------------------------------------------------------------
    # Fallback rate: bound debris only, using Kepler's return-time relation.
    # t_return = 2*pi*G*M_BH/(2*|E|)^(3/2)
    # dM/dt = (dM/dE) * |dE/dt|, where |dE/dt| = 2|E|/(3t).
    # ------------------------------------------------------------------
    bound = eps_phys < 0.0
    eps_bound = eps_phys[bound]
    if eps_bound.size < 100:
        raise RuntimeError(
            f"Only {eps_bound.size} bound-energy samples; cannot make a stable fallback curve."
        )

    bound_edges = np.linspace(float(np.min(eps_bound)), 0.0, 161)
    bound_mass_per_bin, _ = np.histogram(
        eps_bound,
        bins=bound_edges,
        weights=np.full(eps_bound.size, sample_mass_msun),
    )
    bound_dmdE = bound_mass_per_bin / np.diff(bound_edges)
    bound_energy_centers = 0.5 * (bound_edges[:-1] + bound_edges[1:])

    # Bin centers are strictly negative because the final edge is zero.
    return_time_s = (
        2.0 * np.pi * G_CGS * mbh_g
        / (2.0 * np.abs(bound_energy_centers)) ** 1.5
    )
    abs_dE_dt = (2.0 / 3.0) * np.abs(bound_energy_centers) / return_time_s
    mdot_msun_yr = bound_dmdE * abs_dE_dt * YEAR_S
    return_time_days = return_time_s / DAY_S

    good = (
        (bound_mass_per_bin > 0)
        & np.isfinite(return_time_days)
        & np.isfinite(mdot_msun_yr)
        & (return_time_days > 0)
        & (mdot_msun_yr > 0)
    )
    order = np.argsort(return_time_days[good])
    t_plot = return_time_days[good][order]
    mdot_plot = mdot_msun_yr[good][order]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.loglog(t_plot, mdot_plot, lw=2.2)
    ax.set_xlabel("Time since pericentre [days]")
    ax.set_ylabel(r"Fallback rate, $\dot M$ [$M_\odot\,\mathrm{yr}^{-1}$]")
    ax.set_title(r"Red-giant ballistic fallback rate")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fallback_png = RESULTS_DIR / f"fallback_rate_g{args.ngrav}.png"
    fig.savefig(fallback_png, dpi=220)
    plt.close(fig)

    fallback_csv = RESULTS_DIR / f"fallback_rate_g{args.ngrav}.csv"
    np.savetxt(
        fallback_csv,
        np.column_stack((t_plot, mdot_plot)),
        delimiter=",",
        header="return_time_days,mdot_msun_per_year",
        comments="",
    )

    bound_mass_msun = float(np.sum(bound_mass_per_bin))
    peak_index = int(np.argmax(mdot_plot)) if mdot_plot.size else None
    print("RED-GIANT DEBRIS POST-PROCESSING")
    print("================================")
    print(f"M_star = {mstar_msun:.6f} Msun")
    print(f"R_star = {rstar_cm / RSUN_CM:.6f} Rsun")
    print(f"M_BH   = {args.mbh:.6g} Msun")
    print(f"Delta epsilon = {delta_epsilon:.6e} erg/g")
    print(f"Finite energy samples = {n_sample}")
    print(f"Bound mass = {bound_mass_msun:.6f} Msun ({bound_mass_msun/mstar_msun:.3%} of star)")
    if peak_index is not None:
        print(f"Peak fallback = {mdot_plot[peak_index]:.6e} Msun/yr")
        print(f"Peak time = {t_plot[peak_index]:.6g} days")
    print("\nSaved:")
    print(energy_png)
    print(fallback_png)
    print(energy_csv)
    print(fallback_csv)


if __name__ == "__main__":
    main()

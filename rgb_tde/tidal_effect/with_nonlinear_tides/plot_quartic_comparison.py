"""Plot the saved quartic comparisons and the isolated stellar potential."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from binary_tides import NonlinearCouplings, Star
from binary_tides.validity import deformation_metrics


def plot(directory):
    root = Path(__file__).resolve().parent
    directory = Path(directory)
    star = Star.load("MAMS0p15Msun", modes="f")
    matched = NonlinearCouplings.load(
        root / "data/nonlinear/MAMS0p15Msun-f-quartic-fixed-gamma.npz", star)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    colors = {"linear": "#788390", "cubic": "#bf6550", "quartic": "#1a7a82"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for col, case in enumerate(("binary", "encounter")):
        data = {}
        for model in colors:
            with np.load(directory / f"{case}_{model}_f.npz", allow_pickle=False) as saved:
                data[model] = {key: saved[key] for key in ("t", "diag_quadrupoles")}
        tdyn = np.sqrt(star.radius**3 / star.mass)
        scale = star.mass * star.radius**2
        for model, saved in data.items():
            axes[0, col].plot(saved["t"] / tdyn,
                np.linalg.norm(saved["diag_quadrupoles"][:, 0], axis=(-2, -1)) / scale,
                color=colors[model], label=model.capitalize(), lw=1.5)
        reference = data["cubic"]["diag_quadrupoles"][:, 0]
        difference = data["quartic"]["diag_quadrupoles"][:, 0] - reference
        peak = np.linalg.norm(reference, axis=(-2, -1)).max()
        axes[1, col].plot(data["quartic"]["t"] / tdyn,
            100 * np.linalg.norm(difference, axis=(-2, -1)) / peak,
            color=colors["quartic"], lw=1.5)
        axes[0, col].set_title("Bound binary" if case == "binary" else "First encounter")
        axes[1, col].set_xlabel(r"$t / \sqrt{R_\star^3/(GM_\star)}$")
        axes[0, col].legend(frameon=False)
        for ax in axes[:, col]:
            ax.grid(alpha=0.15)
    axes[0, 0].set_ylabel(r"$\|Q_1\|/(M_\star R_\star^2)$")
    axes[1, 0].set_ylabel("Quadrupole difference norm / peak cubic (%)")
    fig.suptitle(r"Matched f-mode tides with a fixed material $\Gamma_1$ closure")
    fig.savefig(directory / "quartic-comparison.png")
    plt.close(fig)

    # A fixed tensor direction makes the cubic instability visible.
    unit = np.zeros((1, 5))
    unit[0, 0] = 1
    cubic = float(matched.cubic_energy(unit))
    if cubic == 0:
        return
    adverse = -np.sign(cubic) * unit
    # V2+V3 has a local maximum at amplitude_barrier along this direction.
    amplitude_barrier = star.omega[0]**2 / (3 * abs(cubic))
    energy_scale = 0.5 * star.omega[0]**2 * amplitude_barrier**2
    sample = np.linspace(0, 3.0, 501)
    u = sample[:, None, None] * amplitude_barrier * adverse[None]
    v2 = 0.5 * star.omega[0]**2 * np.sum(u*u, axis=(-2, -1))
    v3 = matched.cubic_energy(u)
    v4 = matched.quartic_energy(u)
    strain_at_barrier = float(deformation_metrics(
        star, amplitude_barrier * adverse, radial_samples=None,
        angular_order=10)["max_strain_sampled"])
    weak_limit = 0.1 / strain_at_barrier
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(sample, v2 / energy_scale, color=colors["linear"], label=r"$V_2$")
    ax.plot(sample, (v2 + v3) / energy_scale, color=colors["cubic"], label=r"$V_2+V_3$")
    ax.plot(sample, (v2 + v3 + v4) / energy_scale, color=colors["quartic"],
            label=r"$V_2+V_3+V_4$")
    ax.axhline(0, color="#777777", lw=0.7)
    ax.axvline(1, color=colors["cubic"], ls=":", lw=1)
    ax.axvspan(0, min(weak_limit, 3), color="#78ac9d", alpha=0.2,
               label="Sampled strain below 0.1 along this ray")
    ax.set(xlabel="Amplitude / cubic barrier amplitude",
           ylabel="Potential / harmonic energy at cubic barrier",
           title="Polynomial boundedness and the separate weak-strain domain")
    # Show the cubic runaway without flattening it under the quartic growth.
    ax.set_ylim(-10, 12)
    ax.text(0.04, 0.05,
        "Large amplitudes extrapolate the polynomial.\nThey are not validated stellar configurations.",
        transform=ax.transAxes, fontsize=10)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.grid(alpha=0.15)
    fig.savefig(directory / "quartic-potential.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path,
                        default=Path(__file__).resolve().parent / "results/quartic")
    plot(parser.parse_args().directory)

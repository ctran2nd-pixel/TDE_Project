"""Plot the saved f-mode linear/nonlinear comparisons using Matplotlib."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from binary_tides import Star


def main():
    directory = Path(__file__).resolve().parent / "results/nonlinear"
    star = Star.load("MAMS0p15Msun", modes="f")
    tdyn = np.sqrt(star.radius**3 / star.mass)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), constrained_layout=True)
    for column, case in enumerate(("binary", "encounter")):
        linear = np.load(directory / f"{case}_linear_f.npz")
        nonlinear = np.load(directory / f"{case}_nonlinear_f.npz")
        metadata = json.loads((directory / f"{case}_nonlinear_f.json").read_text())
        time = nonlinear["t"] / tdyn
        axes[0,column].plot(time, linear["diag_separation"]/star.radius, color="#687684", label="Linear")
        axes[0,column].plot(time, nonlinear["diag_separation"]/star.radius, color="#195b9c", ls="--", label="Nonlinear")
        scale = np.max(np.linalg.norm(linear["diag_quadrupoles"][:,0], axis=(1,2)))
        difference = np.linalg.norm(nonlinear["diag_quadrupoles"][:,0]-linear["diag_quadrupoles"][:,0], axis=(1,2))
        axes[1,column].plot(time, 100*difference/scale, color="#a5422c")
        energy = nonlinear["diag_E_total"]
        axes[2,column].plot(time, (energy-energy[0])/metadata["energy_reference_scale"], color="#195b9c")
        axes[2,column].ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        axes[0,column].set_title("Bound binary" if case=="binary" else "Close encounter")
        axes[0,column].legend(frameon=False)
        axes[2,column].set_xlabel(r"Time $t/\sqrt{R_\star^3/(G M_\star)}$")
        for ax in axes[:,column]:
            ax.grid(alpha=0.18)
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].set_ylabel(r"Separation $r/R_\star$")
    axes[1,0].set_ylabel(r"$100\|Q_{\rm NL}-Q_{\rm L}\|/\max\|Q_{\rm L}\|$")
    axes[2,0].set_ylabel(r"$(H(t)-H(0))/E_{\rm ref}$")
    fig.suptitle("Leading nonlinear tides: identical initial states\n"
                 "0.15 + 0.15 solar masses, f-mode multiplets, fixed-Gamma1 material EOS closure", fontsize=12)
    fig.savefig(directory / "comparison-f.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

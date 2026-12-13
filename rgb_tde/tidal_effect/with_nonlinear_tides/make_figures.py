"""Plot the saved binary and first-passage tidal-capture simulations.

Usage: python make_figures.py --case all --gif

Every trajectory and stellar surface is reconstructed from saved integration
samples. Lengths are in the unperturbed radius of star 1. Energies are in
E_star = G M_1^2/R_1. Capture time is measured relative to the coupled run's
first pericenter; the point-mass comparison shares the same initial epoch.
If no pericenter event is reached, plots explicitly use the saved minimum R.
No outgoing Kepler orbit or return passage is extrapolated for a figure.
"""

from pathlib import Path
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from binary_tides import BASIS, Star


BLUE = "#17688b"
GOLD = "#ce8623"
GREEN = "#348064"
RED = "#b84045"
PURPLE = "#7d6098"
GRAY = "#858b93"
INK = "#24323e"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#b5bec5",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#dee4e8",
            "grid.alpha": 0.7,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.6,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
        }
    )


def load_case(directory, name):
    path = directory / name
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as source:
        data = {key: source[key].copy() for key in source.files}
    meta = json.loads(path.with_suffix(".json").read_text())
    radius = meta["radii_rsun"][0]
    mass = np.asarray(meta["masses_msun"])
    relative = data["y"][:3].T / radius
    data["positions"] = np.stack(
        (mass[1] / mass.sum() * relative, -mass[0] / mass.sum() * relative), axis=1
    )
    data["E_star"] = mass[0] ** 2 / radius
    data["R_star"] = radius
    return data, meta


def pericenter_reference(data, meta, last=False):
    """Return an event epoch, or the saved minimum separation if none exists."""
    events = meta.get("pericenter_times", [])
    if events:
        return events[-1 if last else 0], True
    index = int(np.argmin(data["diag_separation"]))
    return float(data["t"][index]), False


def xvalues(data, meta, kind, epoch_meta=None, epoch_data=None):
    epoch_meta = meta if epoch_meta is None else epoch_meta
    epoch_data = data if epoch_data is None else epoch_data
    if kind == "binary":
        return data["t"] * meta["time_unit_seconds"] / epoch_meta["Kepler_period_seconds"]
    peri, _ = pericenter_reference(epoch_data, epoch_meta)
    return (data["t"] - peri) * meta["time_unit_seconds"] / 3600


def draw_title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", pad=10)


def put_note(ax, text, xy=(0.04, 0.97), **kwargs):
    ax.text(
        *xy,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        linespacing=1.45,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.87, pad=4),
        **kwargs,
    )


def mode_surface(data, meta, index, samples=181):
    """Actual equatorial linear displacement, without visual amplification."""
    stars = [Star.load(name) for name in meta["star_names"]]
    counts = [len(orders) for orders in meta["mode_orders"]]
    nmodes = sum(counts)
    u = data["y"][6 : 6 + 5 * nmodes, index].reshape(nmodes, 5)
    phi = np.linspace(0, 2 * np.pi, samples)
    directions = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(samples)))
    contours = []
    offset = 0
    for a, star in enumerate(stars):
        selected = np.array(
            [np.flatnonzero(star.n_pg == order)[0] for order in meta["mode_orders"][a]],
            dtype=int,
        )
        norm = np.sqrt((8 * np.pi / 15) * star.mass * star.radius**2 * star.N[selected])
        q = (
            u[offset : offset + counts[a]]
            * (np.where(star.D[selected] < 0, -1.0, 1.0) / norm)[:, None]
        )
        radial = np.einsum("ka,k,aij->ij", q, star.xi_r[selected, -1], BASIS)
        horizontal = np.einsum("ka,k,aij->ij", q, star.xi_h[selected, -1], BASIS)
        rn = directions @ radial.T
        hn = directions @ horizontal.T
        rnn = np.sum(rn * directions, axis=1)
        hnn = np.sum(hn * directions, axis=1)
        displacement = rnn[:, None] * directions + 2 * (hn - hnn[:, None] * directions)
        contour = data["positions"][index, a] + star.radius / data["R_star"] * (
            directions + displacement
        )
        contours.append(contour)
        offset += counts[a]
    return contours


def orbit_panel(ax, data, meta, control, letter="A"):
    for a, color in enumerate((BLUE, GOLD)):
        path = data["positions"][:, a]
        reference = control["positions"][:, a]
        ax.plot(
            reference[:, 0],
            reference[:, 1],
            color=GRAY,
            lw=1,
            ls="--",
            alpha=0.8,
            label="Point masses" if a == 0 else None,
        )
        ax.plot(path[:, 0], path[:, 1], color=color, label=f"Star {a+1}", alpha=0.9)
        ax.scatter(
            *path[0, :2], s=32, facecolors="white", edgecolors=color, linewidths=1.2, zorder=4
        )
        ax.scatter(*path[-1, :2], s=23, color=color, zorder=4)
    ax.scatter(0, 0, marker="+", color=INK, s=35, lw=1.2, zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$x/R_\star$")
    ax.set_ylabel(r"$y/R_\star$")
    draw_title(ax, letter, "Stellar centers of mass")
    ax.legend(loc="upper right", ncol=1)
    put_note(ax, "Open: start   Filled: end\n+ : binary center of mass", xy=(0.025, 0.12))


def snapshot_panel(ax, data, meta, kind, letter="D"):
    peri, is_event = pericenter_reference(data, meta, last=kind == "binary")
    index = int(np.argmin(abs(data["t"] - peri)))
    contours = mode_surface(data, meta, index)
    maximum = 0
    for a, color in enumerate((BLUE, GOLD)):
        center = data["positions"][index, a, :2]
        contour = contours[a][:, :2]
        ax.plot(
            data["positions"][:, a, 0],
            data["positions"][:, a, 1],
            color=color,
            lw=1,
            alpha=0.28,
        )
        ax.add_patch(
            Polygon(
                contour,
                closed=True,
                facecolor=color,
                edgecolor=color,
                lw=1.7,
                alpha=0.82,
                zorder=3,
            )
        )
        ax.add_patch(
            Circle(
                center,
                meta["radii_rsun"][a] / data["R_star"],
                fill=False,
                ec="white",
                ls=(0, (3, 3)),
                lw=0.85,
                zorder=4,
            )
        )
        ax.text(
            *center,
            str(a + 1),
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=13,
            zorder=5,
        )
        maximum = max(maximum, float(np.max(abs(contour))))
    ax.scatter(0, 0, marker="+", color=INK, s=35, zorder=5)
    margin = max(3.7, maximum * 1.22)
    ax.set(
        xlim=(-margin, margin),
        ylim=(-margin, margin),
        xlabel=r"$x/R_\star$",
        ylabel=r"$y/R_\star$",
    )
    ax.set_aspect("equal", adjustable="box")
    draw_title(
        ax,
        letter,
        (
            "Stellar surfaces near pericenter"
            if is_event
            else "Stellar surfaces at saved minimum R"
        ),
    )
    put_note(ax, "Physical displacement scale\nDashed: undeformed surface", xy=(0.03, 0.97))
    radius = data["diag_separation"][index] / data["R_star"]
    actual_time = xvalues(data, meta, kind)[index]
    unit = r"$P_0$" if kind == "binary" else "h"
    sample_label = "Saved sample" if is_event else "No pericenter event. Sample"
    put_note(
        ax,
        f"{sample_label}: t = {actual_time:.3f} {unit}\n" + rf"$R = {radius:.4f}\,R_\star$",
        xy=(0.03, 0.14),
    )


def conservation_panel(ax, data, meta, x, xlabel, letter="F"):
    energy_error = abs(data["diag_E_total"] - data["diag_E_total"][0]) / data["E_star"]
    angular_error = np.linalg.norm(data["diag_J_total"] - data["diag_J_total"][0], axis=1)
    angular_error /= np.linalg.norm(data["diag_J_total"][0])
    ax.semilogy(
        x,
        np.where(energy_error > 0, energy_error, np.nan),
        color=BLUE,
        lw=1,
        label=r"$|E_{\rm tot}(t)-E_{\rm tot}(0)|/E_\star$",
    )
    ax.semilogy(
        x,
        np.where(angular_error > 0, angular_error, np.nan),
        color=GOLD,
        lw=1,
        label=r"$|\mathbf{J}_{\rm tot}(t)-\mathbf{J}_{\rm tot}(0)|/J_{\rm tot}(0)$",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Absolute normalized error")
    maximum_error = max(energy_error.max(), angular_error.max(), 1e-17)
    ax.set_ylim(
        max(1e-18, min(energy_error.max(), angular_error.max()) * 1e-3), maximum_error * 20
    )
    draw_title(ax, letter, "Conservation of the coupled system")
    ax.legend(loc="upper left", fontsize=8.3)
    put_note(
        ax,
        "Maximum errors\n"
        + rf"$E$: {energy_error.max():.1e}    $J$: {angular_error.max():.1e}",
        xy=(0.03, 0.23),
    )


def energy_exchange_panel(ax, data, x, xlabel, letter="C", crop=None):
    scale = 1e4 / data["E_star"]
    eorb = data["diag_E_orb"]
    emode = data["diag_E_modes"].sum(axis=1)
    eint = data["diag_E_interaction"]
    for array, color, label in (
        (eorb, BLUE, r"$\Delta E_{\rm orb}$"),
        (emode, GOLD, r"$\Delta E_{\rm modes}$"),
        (eint, PURPLE, r"$\Delta E_{\rm int}$"),
    ):
        ax.plot(x, scale * (array - array[0]), color=color, label=label)
    ax.axhline(0, color=GRAY, lw=0.7)
    ax.set(xlabel=xlabel, ylabel=r"Energy change / $(10^{-4}E_\star)$")
    if crop is not None:
        ax.set_xlim(*crop)
    draw_title(ax, letter, "Orbital and stellar energy exchange")
    ax.legend(ncol=1, loc="upper right", fontsize=8.5)


def overview(directory, kind):
    data, meta = load_case(directory, kind)
    control, control_meta = load_case(directory, kind + "_point_mass")
    x = xvalues(data, meta, kind)
    xc = xvalues(control, control_meta, kind, epoch_meta=meta, epoch_data=data)
    _, has_pericenter = pericenter_reference(data, meta)
    reference_label = "coupled pericenter" if has_pericenter else "coupled saved minimum R"
    xlabel = r"$t/P_0$" if kind == "binary" else f"Time from {reference_label} [h]"
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.7))
    fig.subplots_adjust(
        left=0.065, right=0.975, bottom=0.185, top=0.86, wspace=0.31, hspace=0.45
    )
    ax = axes.ravel()
    orbit_panel(ax[0], data, meta, control)
    ax[1].plot(
        xc,
        control["diag_separation"] / data["R_star"],
        color=GRAY,
        ls="--",
        lw=1.5,
        label="Point masses",
    )
    ax[1].plot(x, data["diag_separation"] / data["R_star"], color=BLUE, label="Dynamical tides")
    contact = sum(meta["radii_rsun"]) / data["R_star"]
    ax[1].axhline(contact, color=RED, lw=1, ls=":", label=r"$R_1+R_2$")
    ax[1].set(xlabel=xlabel, ylabel=r"Separation $R/R_\star$")
    draw_title(ax[1], "B", "Mutually evolving orbit")
    ax[1].legend(loc="upper right", fontsize=8.4)
    snapshot_panel(ax[3], data, meta, kind)
    conservation_panel(ax[5], data, meta, x, xlabel)
    if kind == "binary":
        energy_exchange_panel(ax[2], data, x, xlabel)
        angles = np.unwrap(meta["pericenter_angles"])
        angles_c = np.unwrap(control_meta["pericenter_angles"])
        times = (
            np.array(meta["pericenter_times"])
            * meta["time_unit_seconds"]
            / meta["Kepler_period_seconds"]
        )
        times_c = (
            np.array(control_meta["pericenter_times"])
            * meta["time_unit_seconds"]
            / meta["Kepler_period_seconds"]
        )
        if len(angles):
            ax[4].plot(
                times,
                np.rad2deg(angles - angles[0]),
                "o-",
                color=BLUE,
                ms=4,
                label="Dynamical tides",
            )
        if len(angles_c):
            ax[4].plot(
                times_c,
                np.rad2deg(angles_c - angles_c[0]),
                "--",
                color=GRAY,
                lw=1.5,
                label="Point masses",
            )
        ax[4].set(xlabel=xlabel, ylabel=r"Pericenter rotation $\Delta\varpi$ [deg]")
        draw_title(ax[4], "E", "Measured apsidal advance")
        if len(angles) or len(angles_c):
            ax[4].legend(loc="upper left")
        if len(angles) < 2:
            put_note(
                ax[4], "Fewer than two coupled pericenters.\nNo apsidal advance measurement."
            )
        fig.suptitle(
            "A bound binary with self-consistent dynamical tides",
            x=0.065,
            y=0.97,
            ha="left",
            fontsize=20,
            weight="bold",
        )
        subtitle = (
            rf"$M_1={meta['masses_msun'][0]:.2f}\,M_\odot$, "
            rf"$M_2={meta['masses_msun'][1]:.2f}\,M_\odot$   |   "
            rf"$R_\star={data['R_star']:.4f}\,R_\odot$   |   "
            rf"$a_0={meta['initial_a_over_Rstar1']:g}\,R_\star$, "
            rf"$e_0={meta['initial_osculating_e']:g}$   |   "
            rf"$P_0={meta['Kepler_period_seconds']/3600:.3f}$ h"
        )
        advance = meta.get("mean_apsidal_advance_degrees")
        advance_text = (
            f"mean measured advance {advance:.3f} deg per orbit."
            if advance is not None
            else "apsidal advance is not measured."
        )
        footer = (
            f"Simulated {meta['duration_seconds']/3600:.2f} h "
            f"({meta['duration_seconds']/meta['Kepler_period_seconds']:g} initial Kepler periods); "
            + advance_text
            + "\n"
            r"$R_\star=R_1$; $E_\star=G M_1^2/R_1$. "
            "Supplied quadrupole stellar modes. Conservative Newtonian model; instantaneous adiabatic initial modes."
        )
    else:
        reached_outbound = meta.get("termination") == "outbound_radius"
        captured = reached_outbound and meta.get("first_pass_capture", False)
        endpoint_label = "Outgoing" if reached_outbound else "Final"
        scale = 1e4 / data["E_star"]
        ax[2].plot(
            xc, scale * control["diag_E_orb"], color=GRAY, ls="--", lw=1.5, label="Point masses"
        )
        ax[2].plot(x, scale * data["diag_E_orb"], color=BLUE, label="Dynamical tides")
        ax[2].axhline(0, color=RED, lw=1, ls=":")
        crop = (max(x[0], -2.0), min(x[-1], 2.0))
        ax[2].set(xlabel=xlabel, ylabel=r"$E_{\rm orb}/(10^{-4}E_\star)$", xlim=crop)
        draw_title(
            ax[2],
            "C",
            (
                "Orbit becomes bound after passage"
                if captured
                else "Orbital energy across passage"
            ),
        )
        ax[2].legend(loc="lower left", fontsize=8.5)
        put_note(
            ax[2],
            f"Initial: {scale*data['diag_E_orb'][0]:+.3f}\n"
            + f"{endpoint_label}: {scale*data['diag_E_orb'][-1]:+.3f}",
            xy=(0.56, 0.97),
        )
        energy_exchange_panel(ax[4], data, x, xlabel, letter="E", crop=crop)
        heading = (
            "A tidal capture in the first close encounter"
            if captured
            else "A close stellar encounter with dynamical tides"
        )
        fig.suptitle(heading, x=0.065, y=0.97, ha="left", fontsize=20, weight="bold")
        outgoing = meta["E_orb_final_in_stellar_units"]
        exponent = int(np.floor(np.log10(abs(outgoing)))) if outgoing else 0
        mantissa = outgoing / 10**exponent
        subtitle = (
            rf"$M_1={meta['masses_msun'][0]:.2f}\,M_\odot$, "
            rf"$M_2={meta['masses_msun'][1]:.2f}\,M_\odot$   |   "
            rf"$v_\infty={meta['v_infinity_kms']:.2f}$ km s$^{{-1}}$   |   "
            rf"$R_{{p,0}}={meta['nominal_rp_over_Rstar1']:g}\,R_\star$   |   "
            rf"{endpoint_label.lower()} $E_{{\rm orb}}/E_\star={mantissa:.3f}\times 10^{{{exponent}}}$"
        )
        outcome = (
            "This run establishes first-pass binding; "
            if captured
            else "This run does not establish first-pass binding; "
        )
        termination_text = (
            f"from incoming to outgoing R = {meta['start_and_outbound_radius_over_Rstar1']:g} Rstar. "
            if reached_outbound
            else f"ended at {meta.get('termination', 'saved endpoint')}, R = {data['diag_separation'][-1]/data['R_star']:.3f} Rstar. "
        )
        footer = (
            f"Simulated {meta['duration_seconds']/3600:.2f} h, "
            + termination_text
            + outcome
            + "subsequent return and permanent capture are not simulated.\n"
            r"$R_\star=R_1$; $E_\star=G M_1^2/R_1$. "
            f"Time zero is the {reference_label}; the control shares the same starting epoch. No damping; initial modes are zero."
        )
    fig.text(0.065, 0.916, subtitle, fontsize=11, color=INK)
    fig.text(0.065, 0.072, footer, fontsize=9.1, color=INK, linespacing=1.65)
    target = directory / f"{kind}_overview"
    fig.savefig(target.with_suffix(".png"), dpi=190)
    fig.savefig(target.with_suffix(".pdf"))
    plt.close(fig)
    return data, meta


def animation(directory, kind, frames=90):
    data, meta = load_case(directory, kind)
    x = xvalues(data, meta, kind)
    if kind == "binary":
        limits = (x[0], min(x[-1], 2.0))
        xlabel = r"$t/P_0$"
    else:
        limits = (max(x[0], -1.5), min(x[-1], 1.5))
        _, has_pericenter = pericenter_reference(data, meta)
        xlabel = (
            "Time from pericenter [h]" if has_pericenter else "Time from saved minimum R [h]"
        )
    targets = np.linspace(*limits, frames)
    indices = np.clip(np.searchsorted(x, targets), 0, len(x) - 1)
    shown = (x >= limits[0]) & (x <= limits[1])
    all_surfaces = [mode_surface(data, meta, i, samples=121) for i in indices]
    span = float(max(np.max(abs(data["positions"][shown, :, :2])) + 1.5, 4.5))
    fig, (ax, energy) = plt.subplots(
        1, 2, figsize=(10.6, 5.6), gridspec_kw={"width_ratios": [1, 1]}
    )
    fig.subplots_adjust(top=0.83, bottom=0.235, left=0.075, right=0.97, wspace=0.32)
    heading = (
        f"Orbiting binary: first {limits[1]-limits[0]:g} periods"
        if kind == "binary"
        else "Stellar tides: the close encounter"
    )
    fig.suptitle(heading, fontsize=17, weight="bold", y=0.97, x=0.075, ha="left")
    fig.text(
        0.075,
        0.895,
        "Actual saved orbit and linear stellar surfaces; physical displacement scale",
        fontsize=10,
    )
    traces, patches = [], []
    for a, color in enumerate((BLUE, GOLD)):
        ax.plot(
            data["positions"][shown, a, 0],
            data["positions"][shown, a, 1],
            color=color,
            lw=0.8,
            alpha=0.25,
        )
        traces.append(ax.plot([], [], color=color, lw=1.8, label=f"Star {a+1}")[0])
        patch = Polygon(
            all_surfaces[0][a][:, :2], closed=True, facecolor=color, edgecolor=color, alpha=0.87
        )
        ax.add_patch(patch)
        patches.append(patch)
    ax.set(xlim=(-span, span), ylim=(-span, span), xlabel=r"$x/R_\star$", ylabel=r"$y/R_\star$")
    ax.set_aspect("equal")
    ax.scatter(0, 0, marker="+", s=30, color=INK)
    ax.legend(loc="upper left", fontsize=8)
    energy_exchange_panel(energy, data, x, xlabel, letter="", crop=limits)
    cursor = energy.axvline(x[indices[0]], color=INK, lw=1, ls=":")
    stamp = ax.text(
        0.03,
        0.04,
        "",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
    )
    footer = r"$E_\star=G M_1^2/R_1$. Conservative Newtonian quadrupole tides."
    if kind == "capture":
        footer += "\nThe animation shows part of the first passage; no later return is drawn."
        if not has_pericenter:
            footer += " No pericenter event was reached."
    fig.text(0.075, 0.064, footer, fontsize=8.7)

    def update(frame):
        i = indices[frame]
        for a in (0, 1):
            trace = data["positions"][indices[0] : i + 1, a]
            traces[a].set_data(trace[:, 0], trace[:, 1])
            patches[a].set_xy(all_surfaces[frame][a][:, :2])
        cursor.set_xdata([x[i], x[i]])
        unit = "P0" if kind == "binary" else "h"
        stamp.set_text(
            f"t = {x[i]:+.3f} {unit}\nR/Rstar = {data['diag_separation'][i]/data['R_star']:.3f}"
        )
        return (*traces, *patches, cursor, stamp)

    movie = FuncAnimation(fig, update, frames=frames, interval=80, blit=False)
    movie.save(directory / f"{kind}_motion.gif", writer=PillowWriter(fps=12), dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--case", choices=["all", "binary", "capture"], default="all")
    parser.add_argument(
        "--gif", action="store_true", help="Also write short animations of saved samples"
    )
    args = parser.parse_args()
    style()
    cases = ("binary", "capture") if args.case == "all" else (args.case,)
    for kind in cases:
        overview(args.results, kind)
        if args.gif:
            animation(args.results, kind)
        print(f"Saved {kind} overview PNG/PDF" + (" and motion GIF" if args.gif else ""))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Density movie of a saved binary run: both stars in the orbital plane, from their modes.

Works for any run saved by :func:`bintides.io.save` whose bodies come from
GYRE models (the interior needs the eigenfunctions). Each frame interpolates
the saved states with cubic Hermite splines (:math:`\dot{\boldsymbol R}=
\boldsymbol V`, :math:`\dot u=p`) and draws

* left: the first-order density :math:`\rho_L=\rho_0(1-\nabla\cdot\xi)` of both
  stars on the equatorial plane (:func:`bintides.density.density_map`, which
  refuses amplitudes outside linear theory), at their barycentric positions,
  with the recent orbit;
* right, top: star 1's compression :math:`-\nabla\cdot\xi` in its own frame,
  with the images of the material circles :math:`r/R_1=0.35,0.65,0.85,1`;
* right, bottom: the energy exchange over the window, with a time cursor.

Displacements are physical (no amplification). The default window is two
initial Kepler periods of a bound run, or :math:`\pm9` dynamical times of
star 1 around the first pericentre of an encounter. ``--preview`` writes five
stills instead of a movie; ``ffmpeg`` is found on ``PATH`` or given with
``--ffmpeg``. A JSON record of the source, window and linear-theory checks is
written next to the output. Usage::

    python scripts/binary_movie.py results/binary/capture --preview
    python scripts/binary_movie.py results/binary/binary --seconds 40
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from binary_figures import STARS, STYLE, panel_exchange  # noqa: E402  (selects Agg)

import matplotlib.pyplot as plt  # noqa: E402

from bintides import __version__  # noqa: E402
from bintides.bodies import Binary  # noqa: E402
from bintides.density import (  # noqa: E402
    density_map,
    equatorial_grid,
    material_contour,
    radial_profiles,
    surface_contour,
)
from bintides.diagnostics import body_positions, energies  # noqa: E402
from bintides.initial import kepler_period  # noqa: E402
from bintides.io import load  # noqa: E402

#: Encoders tried in order, with their quality options.
ENCODERS = (("libx264", ["-preset", "fast", "-crf", "18"]),
            ("libopenh264", ["-b:v", "12M"]),
            ("mpeg4", ["-q:v", "2"]))
PREVIEW_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def default_window(binary: Binary, traj) -> tuple[float, float]:
    """Two Kepler periods of a bound run, else +-9 t_1 about the first pericentre."""
    initial = traj.meta.get("initial", {})
    if traj.solver.get("outbound_radius") is None and "a" in initial:
        return 0.0, min(traj.t[-1], 2.0 * kepler_period(binary, initial["a"]))
    centre = (traj.pericentres.times[0] if len(traj.pericentres)
              else traj.t[np.argmin(traj.separation)])
    half = 9.0 * binary.body1.dynamical_time
    return max(traj.t[0], centre - half), min(traj.t[-1], centre + half)


class Movie:
    """Interpolated states and the figure they are drawn on."""

    def __init__(self, path: Path, window_hours=None, size: int = 256):
        traj = load(path)
        self.binary = binary = Binary.from_spec(traj.meta["binary"])
        self.traj, self.R1 = traj, binary.radii[0]
        start, stop = (default_window(binary, traj) if window_hours is None
                       else binary.units.from_hours(np.asarray(window_hours)))
        if not traj.t[0] <= start < stop <= traj.t[-1]:
            raise ValueError("the window must lie inside the saved run")
        self.window = (float(start), float(stop))
        _, V, u, p = binary.layout.unpack(traj.y)
        self.orbit = CubicHermiteSpline(traj.t, traj.R.T, V.T)
        self.modes = CubicHermiteSpline(traj.t, u.reshape(-1, traj.N).T, p.reshape(-1, traj.N).T)
        self.profiles = [radial_profiles(b) if b.star is not None else None
                         for b in binary.bodies]
        self.grid = equatorial_grid(size)
        rho_c = [binary.units.to_cgs(np.exp(pr.log_rho[0]), "density")
                 for pr in self.profiles if pr is not None]
        self.log_rho_limits = (np.log10(max(rho_c)) - 4.0, np.log10(max(rho_c)))
        self.checks = {"max_inverse_residual": 0.0, "max_abs_divergence": 0.0,
                       "min_density_factor": 1.0}
        probe = [self.maps(t)[0] for t in np.linspace(*self.window, 9)]
        self.compression_limit = max(m.max_divergence for m in probe if m is not None) or 1.0
        self._build()

    def maps(self, t: float):
        """The density maps of both bodies at time ``t`` (None for a bare point mass)."""
        u = self.modes(t).reshape(self.binary.n_modes, 5)
        out = []
        for body, profiles, s in zip(self.binary.bodies, self.profiles, self.binary.mode_slices):
            if profiles is None:
                out.append(None)
                continue
            m = density_map(profiles, body.displacement_amplitudes(u[s]), self.grid)
            self.checks["max_inverse_residual"] = max(self.checks["max_inverse_residual"],
                                                      m.max_inverse_residual)
            self.checks["max_abs_divergence"] = max(self.checks["max_abs_divergence"],
                                                    m.max_divergence)
            self.checks["min_density_factor"] = min(self.checks["min_density_factor"],
                                                    m.minimum_density_factor)
            out.append(m)
        return out

    def _build(self) -> None:
        binary, traj = self.binary, self.traj
        times = np.linspace(*self.window, 600)
        self.paths = body_positions(binary, self.orbit(times).T) / self.R1
        self.path_times = times
        span = np.max(np.abs(self.paths[:, :2])) + 1.5 * max(binary.radii) / self.R1
        with plt.rc_context(STYLE):
            self.fig = plt.figure(figsize=(16, 9), dpi=120, layout="constrained")
            grid = self.fig.add_gridspec(2, 2, width_ratios=(1.4, 1))
            self.ax = self.fig.add_subplot(grid[:, 0])
            self.ax_comp = self.fig.add_subplot(grid[0, 1])
            self.ax_energy = self.fig.add_subplot(grid[1, 1])
            ax = self.ax
            ax.set(xlim=(-span, span), ylim=(-span, span), xlabel=r"$x/R_1$", ylabel=r"$y/R_1$")
            ax.set_aspect("equal")
            ax.grid(False)
            self.images, self.trails, self.surfaces = [], [], []
            for A, (body, color) in enumerate(zip(binary.bodies, STARS)):
                self.images.append(ax.imshow(np.zeros((2, 2)), cmap="magma", origin="upper",
                                             vmin=self.log_rho_limits[0],
                                             vmax=self.log_rho_limits[1], zorder=2))
                self.trails.append(ax.plot([], [], color=color, lw=1.5, alpha=0.7, zorder=1)[0])
                self.surfaces.append(ax.plot([], [], color=color, lw=1.2, zorder=3)[0])
            colorbar = self.fig.colorbar(self.images[0], ax=ax, fraction=0.04, pad=0.02)
            colorbar.set_label(r"$\log_{10}\rho_L$ (g cm$^{-3}$)")
            self.stamp = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=16)

            limit = self.compression_limit
            self.comp = self.ax_comp.imshow(np.zeros((2, 2)), cmap="RdBu_r", vmin=-limit,
                                            vmax=limit, origin="upper",
                                            extent=(-1.16, 1.16, -1.16, 1.16))
            self.rings = [self.ax_comp.plot([], [], color="k", lw=0.8)[0] for _ in range(4)]
            self.ax_comp.set(xlabel=r"$x/R_1$ (star 1 frame)", ylabel=r"$y/R_1$")
            self.ax_comp.set_aspect("equal")
            self.ax_comp.grid(False)
            bar = self.fig.colorbar(self.comp, ax=self.ax_comp, fraction=0.05, pad=0.03)
            bar.set_label(r"$-\nabla\!\cdot\!\xi$")

            hours = binary.units.to_hours(traj.t)
            inside = (traj.t >= self.window[0]) & (traj.t <= self.window[1])
            E = energies(binary, traj.y[:, inside])
            panel_exchange(self.ax_energy, hours[inside], E, binary.body1.energy_scale,
                           r"$t$ (h)")
            self.cursor = self.ax_energy.axvline(hours[inside][0], color="k", lw=1.2)
            self.fig.canvas.draw()
            self.fig.set_layout_engine("none")          # freeze: frames must not jitter

    def draw(self, t: float) -> None:
        """Update every artist to time ``t``."""
        binary, R1 = self.binary, self.R1
        centres = body_positions(binary, self.orbit(t)) / R1
        u = self.modes(t).reshape(binary.n_modes, 5)
        shown = self.path_times <= t
        for A, (body, m, s) in enumerate(zip(binary.bodies, self.maps(t), binary.mode_slices)):
            scale = body.radius / R1
            self.trails[A].set_data(*self.paths[A][:2, shown])
            q = body.displacement_amplitudes(u[s])
            outline = centres[A, :2, None] + scale * surface_contour(body, q)[:2]
            self.surfaces[A].set_data(*outline)
            if m is None:
                continue
            log_rho = np.log10(np.maximum(m.rho_cgs(binary.units), 1e-300))
            self.images[A].set_data(np.ma.masked_where(~m.valid, log_rho))
            half = 1.16 * scale
            self.images[A].set_extent((centres[A, 0] - half, centres[A, 0] + half,
                                       centres[A, 1] - half, centres[A, 1] + half))
            if A == 0:
                self.comp.set_data(np.ma.masked_where(~m.valid, -m.divergence))
                for ring, radius in zip(self.rings, (0.35, 0.65, 0.85, 1.0)):
                    ring.set_data(*material_contour(self.profiles[0], q, radius)[:2])
        hours = float(binary.units.to_hours(t))
        self.cursor.set_xdata([hours, hours])
        separation = np.linalg.norm(self.orbit(t)) / R1
        self.stamp.set_text(rf"$t={hours:.3f}$ h,  $R/R_1={separation:.3f}$")

    def rgb(self) -> bytes:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].tobytes()


def encoder(ffmpeg: str) -> list[str]:
    """The first of :data:`ENCODERS` this ffmpeg can open (being listed is not enough)."""
    for name, options in ENCODERS:
        probe = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                 "color=size=64x64:duration=0.1", "-c:v", name, "-f", "null", "-"]
        if subprocess.run(probe, capture_output=True).returncode == 0:
            return ["-c:v", name, *options]
    raise RuntimeError(f"{ffmpeg} cannot encode with any of {[n for n, _ in ENCODERS]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="saved run (the .npz or its stem)")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "binary")
    ap.add_argument("--window", type=float, nargs=2, metavar=("START", "STOP"),
                    help="simulation time window in hours")
    ap.add_argument("--seconds", type=float, default=30.0, help="movie length")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, default=256, help="pixels across each star's map")
    ap.add_argument("--frames", type=int, default=None, help="encode only the first N frames")
    ap.add_argument("--preview", action="store_true", help="write five stills, no movie")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = ap.parse_args(argv)

    movie = Movie(args.run, args.window, args.size)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.run.with_suffix('').name}-density"
    n = max(2, int(round(args.seconds * args.fps)))
    times = np.linspace(*movie.window, n)
    with plt.rc_context(STYLE):
        if args.preview:
            for j, fraction in enumerate(PREVIEW_FRACTIONS):
                movie.draw(times[round(fraction * (n - 1))])
                movie.fig.savefig(f"{stem}-preview-{j}.png", dpi=movie.fig.dpi)
            target = f"{stem}-preview-*.png"
        else:
            if not args.ffmpeg:
                raise SystemExit("ffmpeg not found on PATH; pass --ffmpeg /path/to/ffmpeg")
            width, height = movie.fig.canvas.get_width_height()
            target = f"{stem}.mp4"
            command = [args.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(args.fps),
                       "-i", "-", "-an", *encoder(args.ffmpeg), "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", target]
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
            try:
                for i, t in enumerate(times[:args.frames]):
                    movie.draw(t)
                    process.stdin.write(movie.rgb())
                    if i % 60 == 0:
                        print(f"frame {i}/{len(times[:args.frames])}", flush=True)
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("ffmpeg encoding failed")
            except BaseException:
                process.kill()
                raise
    record = {"source": str(args.run.resolve()), "version": __version__,
              "window_hours": [float(movie.binary.units.to_hours(t)) for t in movie.window],
              "frames": n, "fps": args.fps, "log10_rho_limits_g_cm3": movie.log_rho_limits,
              "compression_limit": movie.compression_limit, **movie.checks}
    Path(f"{stem}{'-preview' if args.preview else ''}.json").write_text(
        json.dumps(record, indent=2) + "\n")
    print(f"wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Saved trajectory interpolation and density-movie composition."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicHermiteSpline

from binary_tides import Star, BASIS, TIME_SI
from .density import DensityRenderer
from .style import (
    WIDTH,
    HEIGHT,
    FPS,
    BG,
    INK,
    MUTED,
    TEAL,
    GOLD,
    PINK,
    PANEL,
    F,
    FB,
    FM,
    FU,
    font,
    text,
    line,
    circle_dashed,
)


class Movie:
    """Read a saved trajectory, interpolate its states, and compose each frame.

    DensityRenderer handles the physical density reconstruction. This class
    handles the chosen time window, camera, annotations, and energy panel."""

    def __init__(self, root, kind):
        self.root, self.kind = (Path(root), kind)
        self.basis, self.time_unit = (BASIS, TIME_SI)
        with np.load(self.root / "results" / f"{kind}.npz") as z:
            self.data = {k: z[k] for k in z.files}
        self.meta = json.loads((self.root / "results" / f"{kind}.json").read_text())
        self.stars = [Star.load(n, self.root / "data") for n in self.meta["star_names"]]
        self.counts = [len(o) for o in self.meta["mode_orders"]]
        self.ncoords = sum(self.counts) * 5
        t, y = (self.data["t"], self.data["y"])
        self.orbit = CubicHermiteSpline(t, y[:3].T, y[3:6].T)
        self.modes = CubicHermiteSpline(t, y[6 : 6 + self.ncoords].T, y[6 + self.ncoords :].T)
        self.radius = self.stars[0].radius
        self.estar = self.stars[0].mass ** 2 / self.radius
        self.peri = self.meta["pericenter_times"][0]
        self.rotation = np.eye(3)
        if kind == "capture":
            v = self.orbit(self.peri)
            angle = -np.arctan2(v[1], v[0])
            self.rotation[:2, :2] = [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
            self.start = self.peri - 0.8 * 3600 / TIME_SI
            self.stop = self.peri + 0.8 * 3600 / TIME_SI
            self.seconds = 32
            self.title = "Tidal capture"
            self.subtitle = (
                "First close passage  /  Two stars exchanging orbital and oscillation energy"
            )
        else:
            self.start = t[0]
            self.stop = 2 * self.meta["Kepler_period_seconds"] / TIME_SI
            self.seconds = 40
            self.title = "A binary in motion"
            self.subtitle = "Two orbital periods  /  Self-consistent orbit and dynamical tides"
        if self.start < t[0] or self.stop > t[-1]:
            raise ValueError("Video window exceeds saved simulation")
        self.nt = self.seconds * FPS
        self.times = np.linspace(self.start, self.stop, self.nt)
        self.selected = []
        self.renderers = []
        for a, s in enumerate(self.stars):
            use = np.array(
                [np.flatnonzero(s.n_pg == n)[0] for n in self.meta["mode_orders"][a]]
            )
            self.selected.append(use)
            self.renderers.append(DensityRenderer(s, BASIS, use))
        self.equal_star_data = (
            self.meta["star_names"][0] == self.meta["star_names"][1]
            and self.meta["mode_orders"][0] == self.meta["mode_orders"][1]
        )
        half = self.counts[0] * 5
        self.equal_modes = self.equal_star_data and np.array_equal(
            y[6 : 6 + half], y[6 + half : 6 + 2 * half]
        )
        self.main_box = (50, 233, 1300, 975)
        center = np.array([675.0, 613.0])
        paths = self.positions(self.times)
        extent = np.max(np.abs(paths[:, :, :2]), axis=(0, 1)) + 1.3
        self.pixels_per_r = min((1250 - 60) / (2 * extent[0]), (742 - 75) / (2 * extent[1]))
        self.main_center = center
        self.paths = paths
        self.base = self.make_base()
        self.start_wall = time.time()

    def positions(self, t):
        """Return barycentric stellar positions in the fixed display axes."""
        r = np.asarray(self.orbit(t)) @ self.rotation.T / self.radius
        m = np.array([s.mass for s in self.stars])
        return np.stack((m[1] / sum(m) * r, -m[0] / sum(m) * r), axis=-2)

    def pixel(self, xy):
        return np.asarray(xy) * [self.pixels_per_r, -self.pixels_per_r] + self.main_center

    def q_tensors(self, t):
        """Recover each original displacement tensor q from the stored canonical u."""
        u = self.modes(t).reshape(sum(self.counts), 5)
        ans = []
        offset = 0
        for a, s in enumerate(self.stars):
            sel = self.selected[a]
            norm = np.sqrt(8 * np.pi / 15 * s.mass * s.radius**2 * s.N[sel])
            q = (
                u[offset : offset + self.counts[a]]
                * (np.where(s.D[sel] < 0, -1.0, 1.0) / norm)[:, None]
            )
            tensor = np.einsum("na,aij->nij", q, self.basis)
            tensor = np.einsum("ik,nkl,jl->nij", self.rotation, tensor, self.rotation)
            ans.append(tensor)
            offset += self.counts[a]
        return ans

    def display_time(self, t):
        return (t - self.peri if self.kind == "capture" else t) * self.time_unit / 3600

    def energy(self, t):
        """Interpolate the saved orbital, mode, and interaction energies."""
        d = self.data
        eorb = np.interp(t, d["t"], d["diag_E_orb"])
        emode = np.interp(t, d["t"], d["diag_E_modes"].sum(axis=1))
        eint = np.interp(t, d["t"], d["diag_E_interaction"])
        if self.kind == "binary":
            eorb -= d["diag_E_orb"][0]
            emode -= d["diag_E_modes"][0].sum()
            eint -= d["diag_E_interaction"][0]
        return np.array([eorb, emode, eint]) / self.estar * 10000.0

    def make_base(self):
        """Draw the fixed panel geometry, titles, and color scales."""
        im = Image.new("RGB", (WIDTH, HEIGHT), BG)
        d = ImageDraw.Draw(im)
        text(d, (60, 35), "G A I A   /   D Y N A M I C A L   T I D E S", 22, TEAL)
        text(d, (58, 78), self.title, 58, bold=True)
        text(d, (60, 150), self.subtitle, 25, MUTED)
        d.line((60, 198, 1860, 198), fill="#293547", width=1)
        d.rounded_rectangle(self.main_box, radius=16, fill=PANEL)
        text(d, (77, 251), "EQUATORIAL DENSITY", 22, bold=True)
        text(d, (77, 284), "Physical deformation amplitude", 21, MUTED)
        l, t, r, b = self.main_box
        for k in range(-15, 16):
            if not k:
                continue
            x = self.main_center[0] + k * self.pixels_per_r
            y = self.main_center[1] + k * self.pixels_per_r
            if l + 20 < x < r - 20:
                d.line((x, t + 95, x, b - 20), fill="#121e2e")
            if t + 105 < y < b - 20:
                d.line((l + 20, y, r - 20, y), fill="#121e2e")
        x, y = self.main_center
        d.line((x - 6, y, x + 6, y), fill="#4b6177", width=1)
        d.line((x, y - 6, x, y + 6), fill="#4b6177", width=1)
        text(d, (1350, 237), "INSIDE STAR 1", 22, bold=True)
        text(d, (1350, 270), "Lagrangian density change", 23, MUTED)
        text(d, (1380, 644), "Expansion", 18, TEAL, anchor="lt")
        text(d, (1840, 644), "Compression", 18, PINK, anchor="rt")
        self.add_bar(im, (1380, 595, 460, 12), self.renderers[0].clut)
        text(d, (1380, 617), "−16%", 18, MUTED)
        text(d, (1608, 617), "0", 18, MUTED, anchor="mt")
        text(d, (1840, 617), "+16%", 18, MUTED, anchor="rt")
        d.line((1350, 680, 1860, 680), fill="#293547", width=1)
        text(
            d,
            (1350, 696),
            "ENERGY CHANGE" if self.kind == "binary" else "ENERGY EXCHANGE",
            22,
            bold=True,
        )
        text(d, (1855, 700), "10⁻⁴ E★", 18, MUTED, anchor="rt")
        self.chart_box = (1385, 764, 1832, 927)
        vals = np.stack(
            [self.energy(t) for t in np.linspace(self.start, self.stop, 900)], axis=1
        )
        vmin = min(vals.min(), 0.0)
        vmax = max(vals.max(), 0.0)
        pad = (vmax - vmin) * 0.14
        self.ylim = (vmin - pad, vmax + pad)

        def coords(k):
            l, t, r, b = self.chart_box
            return np.column_stack(
                (
                    np.linspace(l, r, vals.shape[1]),
                    b - (vals[k] - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (b - t),
                )
            )

        for val in np.linspace(self.ylim[0], self.ylim[1], 4):
            yy = self.chart_y(val)
            d.line((1385, yy, 1832, yy), fill="#1b293b", width=1)
            text(d, (1373, yy), f"{val:.1f}", 18, MUTED, anchor="rm")
        yy = self.chart_y(0)
        d.line((1385, yy, 1832, yy), fill="#3f526a", width=1)
        self.chart_curves = [coords(k) for k in range(3)]
        for k, col in enumerate(["#294958", "#5e4b31", "#473b58"]):
            line(d, self.chart_curves[k], col, 2)
        for x0, label, col in [
            (1350, "Orbit", TEAL),
            (1510, "Modes", GOLD),
            (1680, "Interaction", PINK),
        ]:
            d.line((x0, 735, x0 + 24, 735), fill=col, width=3)
            text(d, (x0 + 34, 724), label, 20, MUTED)
        text(d, (60, 1004), "DENSITY", 20, bold=True)
        self.add_bar(im, (190, 1007, 435, 13), self.renderers[0].lut)
        for value in [0.02, 0.2, 2, 20, 200]:
            x = (
                190
                + (np.log10(value) - self.renderers[0].logmin)
                / (self.renderers[0].logmax - self.renderers[0].logmin)
                * 435
            )
            text(d, (x, 1028), str(value), 18, MUTED, anchor="mt")
        text(d, (656, 1004), "g cm⁻³  ·  logarithmic scale", 20, MUTED)
        text(
            d,
            (1858, 1011),
            "0.15 M☉ + 0.15 M☉   ·   11 quadrupole modes / star",
            20,
            MUTED,
            anchor="rt",
        )
        text(
            d,
            (1858, 1041),
            "Density reconstructed from the saved linear stellar modes",
            18,
            MUTED,
            anchor="rt",
        )
        return im

    @staticmethod
    def add_bar(im, box, lut):
        x, y, w, h = box
        pixels = lut[np.linspace(0, len(lut) - 1, w).astype(int)][None, :, :]
        im.paste(Image.fromarray(np.repeat(pixels, h, axis=0)), (x, y))

    def chart_y(self, v):
        l, t, r, b = self.chart_box
        return b - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (b - t)

    def frame(self, index):
        """Draw one frame from a saved-state interpolation at the chosen time."""
        t = float(self.times[index])
        fraction = index / (self.nt - 1)
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        time_label = (
            "TIME FROM CLOSEST APPROACH" if self.kind == "capture" else "ELAPSED PHYSICAL TIME"
        )
        text(d, (1860, 45), time_label, 20, MUTED, anchor="rt")
        tt = self.display_time(t)
        text(
            d,
            (1860, 78),
            f"{tt:+.3f} h" if self.kind == "capture" else f"{tt:.3f} h",
            40,
            INK,
            anchor="rt",
            mono=True,
        )
        note = (
            f"Separation  {np.linalg.norm(self.orbit(t)) / self.radius:.3f} R★"
            if self.kind == "capture"
            else f"Orbit  {t * self.time_unit / self.meta['Kepler_period_seconds']:.3f} / 2"
        )
        text(d, (1860, 139), note, 23, MUTED, anchor="rt")
        first = max(0, index - (self.nt // 3 if self.kind == "binary" else self.nt))
        for a, col in enumerate([TEAL, GOLD]):
            path = self.pixel(self.paths[first : index + 1, a, :2])
            if len(path) > 1:
                rgb = tuple((int(col.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)))
                cuts = np.linspace(0, len(path) - 1, 15).astype(int)
                for j in range(14):
                    weight = 0.1 + 0.44 * j / 13
                    color = tuple(
                        (round(PANEL[k] * (1 - weight) + rgb[k] * weight) for k in range(3))
                    )
                    line(d, path[cuts[j] : cuts[j + 1] + 1], color, 2)
        q = self.q_tensors(t)
        fields = [self.renderers[0].render(q[0])]
        fields.append(fields[0] if self.equal_modes else self.renderers[1].render(q[1]))
        centers = self.pixel(self.paths[index, :, :2])
        for a, (center, field) in enumerate(zip(centers, fields)):
            density, compression, profiles = field
            rr = self.stars[a].radius / self.radius * self.pixels_per_r
            sz = round(2 * self.renderers[a].extent * rr)
            sprite = density.resize((sz, sz), Image.Resampling.LANCZOS)
            im.paste(sprite, (round(center[0] - sz / 2), round(center[1] - sz / 2)), sprite)
            contour = self.renderers[a].contour(profiles) * [rr, -rr] + center
            line(d, contour, "#a27079", 1)
            text(
                d,
                (center[0], center[1] - rr - 22),
                f"STAR {a + 1}",
                18,
                [TEAL, GOLD][a],
                anchor="mm",
            )
        center = np.array([1608, 448])
        rr = 130
        compression = fields[0][1]
        sz = round(2 * self.renderers[0].extent * rr)
        sprite = compression.resize((sz, sz), Image.Resampling.LANCZOS)
        im.paste(sprite, (round(center[0] - sz / 2), round(center[1] - sz / 2)), sprite)
        circle_dashed(d, center, rr)
        contour = self.renderers[0].contour(fields[0][2]) * [rr, -rr] + center
        line(d, contour, "#a6b9cc", 1)
        for radius in [0.35, 0.65, 0.85]:
            curve = self.renderers[0].contour(fields[0][2], radius) * [rr, -rr] + center
            line(d, curve, "#536075", 1)
        xx, yy = (93, 936)
        d.line((xx, yy, xx + self.pixels_per_r, yy), fill="#adc1d7", width=3)
        d.line((xx, yy - 5, xx, yy + 5), fill="#adc1d7", width=2)
        d.line(
            (xx + self.pixels_per_r, yy - 5, xx + self.pixels_per_r, yy + 5),
            fill="#adc1d7",
            width=2,
        )
        text(d, (xx + self.pixels_per_r / 2, yy - 15), "1 R★", 20, MUTED, anchor="mb")
        for k, col in enumerate([TEAL, GOLD, PINK]):
            stop = max(1, round(fraction * (len(self.chart_curves[k]) - 1)))
            line(d, self.chart_curves[k][: stop + 1], col, 3)
        l, top, r, bottom = self.chart_box
        px = l + fraction * (r - l)
        d.line((px, top, px, bottom), fill="#8393a8", width=1)
        for v, col in zip(self.energy(t), [TEAL, GOLD, PINK]):
            py = self.chart_y(v)
            d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=col)
        for frac in [0, 0.5, 1]:
            label = f"{self.display_time(self.start + frac * (self.stop - self.start)):.1f}"
            text(d, (l + frac * (r - l), bottom + 8), label, 18, MUTED, anchor="mt")
        text(d, (1832, 975), "time [h]", 18, MUTED, anchor="rt")
        status = (
            ("CLOSEST APPROACH" if abs(tt) < 0.035 else "INCOMING" if tt < 0 else "OUTGOING")
            if self.kind == "capture"
            else "COUPLED ORBIT + STELLAR MODES"
        )
        text(
            d,
            (1270, 252),
            status,
            20,
            (GOLD if tt > 0 else TEAL) if self.kind == "capture" else MUTED,
            anchor="rt",
        )
        return im

    def write_metadata(self, out):
        """Record the source hashes, physical window, and reconstruction checks."""
        hashes = {}
        for p in [
            self.root / "results" / f"{self.kind}.npz",
            self.root / "results" / f"{self.kind}.json",
            self.root / "data" / f"{self.stars[0].name}.npz",
        ]:
            hashes[str(p.relative_to(self.root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        record = {
            "case": self.kind,
            "source_sha256": hashes,
            "video_resolution": [WIDTH, HEIGHT],
            "fps": FPS,
            "frames": self.nt,
            "video_duration_seconds": self.seconds,
            "physical_start_seconds": self.start * self.time_unit,
            "physical_end_seconds": self.stop * self.time_unit,
            "time_mapping": "Uniform physical time within the displayed window; no extrapolation",
            "source_time_interpolation": "Cubic Hermite using stored positions/velocities and mode coordinates/momenta",
            "density": "Equatorial slice. Material map x=r+xi. rho_L=rho_0*(1-div xi), first order in displacement.",
            "displacement_amplification": 1.0,
            "compression": "Delta_L rho/rho_0 = -div xi",
            "density_color_limits_g_cm3": [0.02, 210.0],
            "compression_color_limits": [-0.16, 0.16],
            "max_inverse_residual_over_Rstar": max(
                (s.max_inverse_residual for s in self.renderers)
            ),
            "max_sampled_abs_divergence": max((s.max_divergence for s in self.renderers)),
            "min_sampled_density_factor": min(
                (s.minimum_density_factor for s in self.renderers)
            ),
            "identical_stars_and_mode_states": self.equal_modes,
            "scope": "Saved Newtonian, nonrotating, undamped linear quadrupole modes with orbital backreaction. Capture movie covers first encounter only.",
        }
        out.write_text(json.dumps(record, indent=2) + "\n")

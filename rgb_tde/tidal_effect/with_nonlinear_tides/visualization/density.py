"""Equatorial density reconstruction from saved linear stellar modes.

The material map is x = r + xi. At each material point the first-order
density is rho_L = rho_0 * (1 - div xi). This module contains no orbit
integration or screen-layout decisions."""

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap


class DensityRenderer:
    """Reconstruct one star on an equatorial Cartesian pixel grid."""

    def __init__(self, star, basis, selected, size=448):
        self.star = star
        self.basis = basis
        self.selected = selected
        self.size = size
        self.extent = 1.16
        self.nr = 4097
        self.radial = np.linspace(0, 1, self.nr)
        r, unique = np.unique(star.r, return_index=True)
        xir = PchipInterpolator(r, star.xi_r[selected][:, unique], axis=1)
        xih = PchipInterpolator(r, star.xi_h[selected][:, unique], axis=1)
        grid = np.minimum(self.radial, r[-1])
        self.xr = xir(grid)
        self.xh = xih(grid)
        self.div = xir.derivative()(grid) + (2 * self.xr - 6 * self.xh) / np.maximum(
            grid, 1e-12
        )
        self.div[:, 0] = 0.0
        self.logrho = PchipInterpolator(r, np.log(np.maximum(star.rho[unique], 1e-30)))(grid)
        self.rho_unit = 1.988409870698051e30 / 695700000.0**3 / 1000
        coords = (np.arange(size, dtype=np.float64) + 0.5) / size * (
            2 * self.extent
        ) - self.extent
        self.xx, self.yy = np.meshgrid(coords, -coords)
        self.cmap = LinearSegmentedColormap.from_list(
            "stellar_density",
            [
                (0.0, "#151a33"),
                (0.18, "#403067"),
                (0.38, "#943c63"),
                (0.58, "#e36145"),
                (0.77, "#ffad60"),
                (0.92, "#ffe0a0"),
                (1.0, "#fff8e3"),
            ],
        )
        self.compression_cmap = LinearSegmentedColormap.from_list(
            "compression",
            [
                (0.0, "#7ae7f2"),
                (0.22, "#248db6"),
                (0.5, "#192235"),
                (0.78, "#c45181"),
                (1.0, "#ffc1c7"),
            ],
        )
        self.lut = (self.cmap(np.linspace(0, 1, 4096))[:, :3] * 255).astype(np.uint8)
        self.clut = (self.compression_cmap(np.linspace(0, 1, 4096))[:, :3] * 255).astype(
            np.uint8
        )
        self.logmin, self.logmax = (np.log10(0.02), np.log10(210.0))
        self.compression_limit = 0.16
        self.max_inverse_residual = 0.0
        self.max_divergence = 0.0
        self.minimum_density_factor = 1.0

    def profiles(self, q):
        """Combine radial eigenfunctions with mode tensors q[n,i,j]."""
        a = np.einsum("nr,nij->rij", self.xr, q, optimize=True)
        b = np.einsum("nr,nij->rij", self.xh, q, optimize=True)
        div = np.einsum("nr,nij->rij", self.div, q, optimize=True)
        return np.stack(
            (
                a[:, 0, 0],
                a[:, 0, 1],
                a[:, 1, 1],
                b[:, 0, 0],
                b[:, 0, 1],
                b[:, 1, 1],
                div[:, 0, 0],
                div[:, 0, 1],
                div[:, 1, 1],
            ),
            axis=0,
        )

    def sample(self, profiles, r):
        """Linearly sample precomputed radial profiles at normalized radii."""
        index = np.clip(r, 0.0, 1.0) * (self.nr - 1)
        lower = np.minimum(index.astype(np.int32), self.nr - 2)
        frac = index - lower
        return profiles[:, lower] * (1 - frac)[None] + profiles[:, lower + 1] * frac[None]

    def displacement(self, profiles, x, y):
        """Return xi_x/R_star and xi_y/R_star on the equatorial plane."""
        r = np.sqrt(x * x + y * y)
        nx, ny = (x / np.maximum(r, 1e-14), y / np.maximum(r, 1e-14))
        a, ax, ay, b, bx, by = self.sample(profiles[:6], r)
        nn = (a - 2 * b) * nx * nx + 2 * (ax - 2 * bx) * nx * ny + (ay - 2 * by) * ny * ny
        return (nn * nx + 2 * (b * nx + bx * ny), nn * ny + 2 * (bx * nx + by * ny))

    def render(self, q):
        """Invert x = r + xi and paint rho_L = rho_0 (1 - div xi).

        Five fixed-point iterations place the material density on the image grid.
        The displacement amplitude is physical and the density is first order."""
        profiles = self.profiles(q)
        x, y = (self.xx.copy(), self.yy.copy())
        for _ in range(5):
            dx, dy = self.displacement(profiles, x, y)
            x, y = (self.xx - dx, self.yy - dy)
        r = np.sqrt(x * x + y * y)
        valid = r <= self.star.r[-1]
        nx, ny = (x / np.maximum(r, 1e-14), y / np.maximum(r, 1e-14))
        dxx, dxy, dyy = self.sample(profiles[6:], r)
        divergence = dxx * nx * nx + 2 * dxy * nx * ny + dyy * ny * ny
        factor = 1 - divergence
        self.max_divergence = max(self.max_divergence, float(np.max(np.abs(divergence[valid]))))
        self.minimum_density_factor = min(
            self.minimum_density_factor, float(np.min(factor[valid]))
        )
        if np.any(factor[valid] <= 0):
            raise ValueError("Linear material density became nonpositive")
        dx, dy = self.displacement(profiles, x, y)
        residual = np.hypot(x + dx - self.xx, y + dy - self.yy)
        self.max_inverse_residual = max(
            self.max_inverse_residual, float(np.max(residual[valid]))
        )
        if self.max_inverse_residual > 0.0002:
            raise ValueError("Material-map inverse is insufficiently converged")
        log_rho0 = self.sample(self.logrho[None], r)[0]
        log_rho = (
            log_rho0 + np.log(np.maximum(factor, 1e-20)) + np.log(self.rho_unit)
        ) / np.log(10.0)
        colors = self.lut[
            np.clip(
                (log_rho - self.logmin) / (self.logmax - self.logmin) * 4095, 0, 4095
            ).astype(int)
        ]
        alpha = np.clip((self.star.r[-1] - r) * self.size / (2 * self.extent) + 0.5, 0, 1)
        alpha[~valid] = 0
        density_rgba = np.dstack((colors, (alpha * 255).astype(np.uint8)))
        cindex = np.clip((-divergence / self.compression_limit + 1) / 2 * 4095, 0, 4095).astype(
            int
        )
        compression_rgba = np.dstack((self.clut[cindex], (alpha * 255).astype(np.uint8)))
        return (Image.fromarray(density_rgba), Image.fromarray(compression_rgba), profiles)

    def contour(self, profiles, radius=1.0, samples=240):
        phi = np.linspace(0, 2 * np.pi, samples)
        x, y = (radius * np.cos(phi), radius * np.sin(phi))
        dx, dy = self.displacement(profiles, x, y)
        return np.column_stack((x + dx, y + dy))

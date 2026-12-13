r"""Adiabatic non-radial (and radial) oscillation modes of a spherical star.

Stellar units throughout: G = M_star = R_star = 1, x = r/R_star.

Equations
---------
Dziembowski variables in GYRE's scaling (regular at the centre for every l):

    y1 = x^{2-l} xi_r / r
    y2 = x^{2-l} (p'/rho + Phi') / (g r)
    y3 = x^{2-l} Phi' / (g r)
    y4 = x^{2-l} (dPhi'/dr) / g

    x dy1/dx = (V/G1 - 1 - l) y1 + (l(l+1)/(c1 w^2) - V/G1) y2 + (V/G1) y3
    x dy2/dx = (c1 w^2 - As) y1 + (As - U + 3 - l) y2 - As y3
    x dy3/dx = (3 - U - l) y3 + y4
    x dy4/dx = U As y1 + (U V/G1) y2 + (l(l+1) - U V/G1) y3 + (2 - U - l) y4

    centre :  c1 w^2 y1 - l y2 = 0 ,   l y3 - y4 = 0
    surface:  y1 - y2 + y3 = 0  (delta p = 0) ,   U y1 + (l+1) y3 + y4 = 0

with V = g r rho/P, U = 4 pi rho r^3/m, c1 = x^3/m, As = r N^2/g, G1 = Gamma_1.
The first equation is re-derived in the notes from continuity + delta p/p = G1 delta rho/rho;
the rest are checked numerically against the GYRE frequencies and overlaps of MAMS1Msun.

Eigenfunctions returned in the convention xi = xi_r(r) Y n + xi_h(r) r grad Y:
    xi_r = x^{l-1} y1 ,   xi_h = x^{l-1} y2 / (c1 w^2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

G_CGS = 6.67430e-8
_trapz = getattr(np, 'trapezoid', None) or np.trapz      # numpy 2.x / 1.x


# ----------------------------------------------------------------------------- background
@dataclass
class Background:
    name: str
    x: np.ndarray        # r/R, increasing, x[0] = 0
    rho: np.ndarray      # M/R^3
    m: np.ndarray        # M
    P: np.ndarray        # G M^2/R^4
    G1: np.ndarray       # Gamma_1
    As: np.ndarray       # r N^2/g
    M_g: float = 1.0
    R_cm: float = 1.0

    def __post_init__(self):
        x, rho, m, P = self.x, self.rho, self.m, self.P
        with np.errstate(divide='ignore', invalid='ignore'):
            V2 = np.where(x > 0, rho * m / (P * np.maximum(x, 1e-300) ** 3), 4 * np.pi * rho[0] ** 2 / (3 * P[0]))
            U = np.where(x > 0, 4 * np.pi * rho * x ** 3 / np.maximum(m, 1e-300), 3.0)
            c1 = np.where(x > 0, x ** 3 / np.maximum(m, 1e-300), 3.0 / (4 * np.pi * rho[0]))
        self.V2, self.U, self.c1 = V2, U, c1                 # V = V2 x^2
        self._ip = {k: PchipInterpolator(x, v) for k, v in
                    dict(V2=V2, U=U, c1=c1, As=self.As, G1=self.G1, rho=rho, m=m, P=P).items()}

    def __call__(self, key, x):
        return self._ip[key](x)

    @property
    def U_bind(self):
        return float(_trapz(4 * np.pi * self.x * self.rho * self.m, self.x))

    # -- constructors
    @classmethod
    def polytrope(cls, n=1.5, G1=None, npts=4000):
        """Lane-Emden polytrope, M = R = 1. Gamma_1 = 1 + 1/n unless given (then As != 0)."""
        f = lambda s, y: [y[1], -max(y[0], 0.0) ** n - 2 * y[1] / s]
        ev = lambda s, y: y[0]; ev.terminal = True
        s0 = 1e-6
        sol = solve_ivp(f, [s0, 20], [1 - s0 ** 2 / 6, -s0 / 3], events=ev, rtol=1e-12, atol=1e-14,
                        dense_output=True)
        s1 = sol.t_events[0][0]; dth1 = sol.sol(s1)[1]
        # grid dense near the surface, where the coefficients vary fastest
        u = np.linspace(0, 1, npts)
        x = 1 - (1 - u) ** 2
        x[0] = 0.0
        s = np.clip(x * s1, s0, s1)
        th, dth = sol.sol(s)
        th = np.maximum(th, 0.0); th[-1] = 0.0
        rhoc = s1 / (4 * np.pi * (-dth1))
        rho = rhoc * th ** n
        m = (-s ** 2 * dth) / (s1 ** 2 * (-dth1)); m[0] = 0.0; m[-1] = 1.0
        Pc = 4 * np.pi * rhoc ** 2 / ((n + 1) * s1 ** 2)
        P = Pc * th ** (n + 1)
        g1 = (1 + 1 / n) if G1 is None else G1
        G1a = np.full_like(x, g1)
        # As = V (n/(n+1) - 1/G1),  V = m rho/(P x) = (n+1) s1^2 ... use the ratio directly
        with np.errstate(divide='ignore', invalid='ignore'):
            V = np.where((x > 0) & (P > 0), m * rho / (P * np.maximum(x, 1e-300)), 0.0)
        As = V * (n / (n + 1) - 1 / g1)
        # surface point has P = rho = 0: keep it out of the coefficient tables
        keep = slice(0, npts - 1)
        bg = cls(name=f"poly_n{n:g}", x=x[keep], rho=rho[keep], m=m[keep], P=P[keep], G1=G1a[keep],
                 As=As[keep])
        bg.poly = dict(n=n, s1=s1, dth1=dth1, rhoc=rhoc, sol=sol.sol)
        return bg

    @classmethod
    def from_mesa_hse(cls, path, name=None, refine=8):
        """MESA model made exactly hydrostatic: keep rho(r), m(r), Gamma_1(r); integrate dP/dr = -rho m/r^2 in
        from the surface (P_surface from MESA), on a refined grid; N^2 from the new P, rho, Gamma_1."""
        b = cls.from_mesa(path, name)
        x0 = b.x
        t = np.linspace(0, 1, refine + 1)[:-1]
        x = np.append((x0[:-1, None] + np.diff(x0)[:, None] * t[None, :]).ravel(), x0[-1])
        rho = PchipInterpolator(x0, b.rho)(x)
        m = PchipInterpolator(x0, b.m)(x)
        G1 = PchipInterpolator(x0, b.G1)(x)
        dPdx = np.zeros_like(x)
        mask = x > 0
        dPdx[mask] = -rho[mask] * m[mask] / x[mask]**2
        P = np.empty_like(x); P[-1] = b.P[-1]
        P[:-1] = P[-1] + np.cumsum((0.5 * (dPdx[1:] + dPdx[:-1]) * np.diff(x))[::-1])[::-1] * -1
        # As = (1/G1) dlnP/dlnr - dlnrho/dlnr from the new profiles (spline derivatives)
        lnP = PchipInterpolator(x, np.log(P)); lnr = PchipInterpolator(x, np.log(rho))
        As = np.zeros_like(x)
        mask = (x > 0) & (G1 > 0) & (P > 0) & (rho > 0)
        
        dlnP = lnP.derivative()(x)
        dlnrho = lnr.derivative()(x)
        
        As[mask] = x[mask] * (
            dlnP[mask] / G1[mask] - dlnrho[mask]
        )
        bb = cls(name=(name or b.name) + '_hse', x=x, rho=rho, m=m, P=P, G1=G1, As=As, M_g=b.M_g, R_cm=b.R_cm)
        return bb

    @classmethod
    def from_mesa(cls, path, name=None):
        """MESA format-101 GYRE model (``<name>.mesa``)."""
        with open(path) as fh:
            head = fh.readline().split()
        M, R = float(head[1]), float(head[2])
        d = np.loadtxt(path, skiprows=1)
        r, m, P, rho, N2, G1 = d[:, 1], d[:, 2], d[:, 4], d[:, 6], d[:, 8], d[:, 9]
        x = r / R
        g = G_CGS * m / np.maximum(r, 1e-30) ** 2
        As = np.where(r > 0, r * N2 / np.where(g > 0, g, 1.0), 0.0)
        # stellar units
        rho_s = rho * R ** 3 / M
        m_s = m / M
        P_s = P * R ** 4 / (G_CGS * M ** 2)
        return cls(name=name or path.split('/')[-1].replace('.mesa', ''), x=x, rho=rho_s, m=m_s, P=P_s,
                   G1=G1.copy(), As=As, M_g=M, R_cm=R)


# ----------------------------------------------------------------------------- mode solver
@dataclass
class Mode:
    l: int
    n_pg: int
    omega: float
    x: np.ndarray
    xi_r: np.ndarray
    xi_h: np.ndarray
    dxi_r: np.ndarray     # d xi_r / dx
    dxi_h: np.ndarray
    norm: float           # N = int rho x^2 (xi_r^2 + l(l+1) xi_h^2) dx
    overlap: float        # D = int rho x^{l+1} (xi_r + (l+1) xi_h) dx   (tidal overlap, l >= 2)


class ModeSolver:
    """Shooting on a fixed grid with a 4th-order Magnus integrator (exact for stiff, piecewise-smooth A).

    For y' = (A(x)/x) y, each cell [x_k, x_{k+1}] uses the two-point Gauss Magnus step
        Omega = h/2 (B1 + B2) + sqrt(3)/12 h^2 [B2, B1],  B = A(x)/x at the Gauss points,
    and Y_{k+1} = expm(Omega) Y_k. Columns are re-normalised as we go.
    """

    def __init__(self, bg: Background, l: int, x_fit=0.5, x_in=None, x_out=None, sub=6):
        self.bg, self.l = bg, l
        self.x_in = x_in if x_in is not None else max(bg.x[1] * 0.5, 1e-4)
        self.x_out = x_out if x_out is not None else bg.x[-1]
        xs = bg.x[(bg.x > self.x_in) & (bg.x < self.x_out)]
        base = np.unique(np.concatenate([[self.x_in], xs, [self.x_out]]))
        # subdivide every model cell
        t = np.linspace(0, 1, sub + 1)[:-1]
        grid = (base[:-1, None] + np.diff(base)[:, None] * t[None, :]).ravel()
        self.grid = np.append(grid, base[-1])
        k = np.searchsorted(self.grid, x_fit)
        self.x_fit = self.grid[k]
        self.k_fit = k
        h = np.diff(self.grid)
        xm = 0.5 * (self.grid[:-1] + self.grid[1:])
        g1 = xm - h / (2 * np.sqrt(3)); g2 = xm + h / (2 * np.sqrt(3))
        self.h = h
        self._c1, self._c2 = [self._coeffs(g) for g in (g1, g2)]
        self._g1, self._g2 = g1, g2

    def _coeffs(self, x):
        b = self.bg
        return dict(V=b('V2', x) * x * x, U=b('U', x), c1=b('c1', x), As=b('As', x), G1=b('G1', x), x=x)

    def _Amat(self, c, w2):
        l = self.l; L = l * (l + 1)
        V, U, c1, As, G1, x = c['V'], c['U'], c['c1'], c['As'], c['G1'], c['x']
        A = np.zeros((len(x), 4, 4))
        A[:, 0, 0] = V / G1 - 1 - l
        A[:, 0, 1] = (L / (c1 * w2) if L else 0.0) - V / G1
        A[:, 0, 2] = V / G1
        A[:, 1, 0] = c1 * w2 - As
        A[:, 1, 1] = As - U + 3 - l
        A[:, 1, 2] = -As
        A[:, 2, 2] = 3 - U - l
        A[:, 2, 3] = 1.0
        A[:, 3, 0] = U * As
        A[:, 3, 1] = U * V / G1
        A[:, 3, 2] = L - U * V / G1
        A[:, 3, 3] = 2 - U - l
        return A / x[:, None, None]

    def A(self, x, w2):
        return self._Amat(self._coeffs(np.atleast_1d(np.asarray(x, float))), w2)[0] * np.atleast_1d(x)[0]

    def _steps(self, w2):
        B1 = self._Amat(self._c1, w2); B2 = self._Amat(self._c2, w2)
        h = self.h[:, None, None]
        Om = 0.5 * h * (B1 + B2) + (np.sqrt(3) / 12) * h * h * (B2 @ B1 - B1 @ B2)
        return expm(Om)

    def _centre_start(self, w2):
        l, c1 = self.l, self.bg('c1', self.x_in)
        if l == 0:
            return np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        return np.array([[l / (c1 * w2), 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, float(l)]])

    def _surface_start(self, w2):
        l, U = self.l, self.bg('U', self.x_out)
        return np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-U, -(l + 1.0)]])

    def _shoot(self, w2, keep=False):
        E = self._steps(w2)
        kf = self.k_fit
        Yc = self._centre_start(w2); out_c = [Yc]; sc_c = [1.0]
        for k in range(kf):
            Yc = E[k] @ Yc
            s = np.linalg.norm(Yc); Yc = Yc / s
            if keep: out_c.append(Yc); sc_c.append(s)
        # inward from the surface uses the inverse step
        Ys = self._surface_start(w2); out_s = [Ys]; sc_s = [1.0]
        Einv = np.linalg.inv(E[kf:])
        for k in range(len(Einv) - 1, -1, -1):
            Ys = Einv[k] @ Ys
            s = np.linalg.norm(Ys); Ys = Ys / s
            if keep: out_s.append(Ys); sc_s.append(s)
        if keep:
            return Yc, Ys, (out_c, sc_c), (out_s[::-1], sc_s[::-1])
        return Yc, Ys

    def discriminant(self, w):
        Yc, Ys = self._shoot(w * w)
        Yc = Yc / np.linalg.norm(Yc, axis=0); Ys = Ys / np.linalg.norm(Ys, axis=0)
        return np.linalg.det(np.hstack([Yc, Ys]))

    def scan(self, w_grid):
        Dv = np.array([self.discriminant(w) for w in w_grid])
        roots = []
        for i in range(len(w_grid) - 1):
            if np.sign(Dv[i]) != np.sign(Dv[i + 1]):
                try:
                    roots.append(brentq(self.discriminant, w_grid[i], w_grid[i + 1], xtol=1e-13, rtol=1e-13))
                except ValueError:
                    pass
        return np.array(roots), Dv

    def eigenfunction(self, w):
        b, l = self.bg, self.l
        w2 = w * w
        Yc, Ys, (oc, sc), (os_, ss) = self._shoot(w2, keep=True)
        M = np.hstack([Yc, -Ys])
        _, sv, vt = np.linalg.svd(M)
        c = vt[-1]
        # undo the running normalisations: centre side forward, surface side backward from the fit point
        kf = self.k_fit
        n = len(self.grid)
        y = np.empty((4, n))
        # centre side: oc[k] = Y_k / prod_{j<=k} s_j ; at fit point value = Yc (prod of all s)
        cum = np.cumprod(sc)               # cum[k] = prod_{j<=k} s_j (s_0 = 1)
        for k in range(kf + 1):
            y[:, k] = oc[k] @ c[:2] * (cum[k] / cum[kf])
        cum2 = np.cumprod(ss[::-1])[::-1]  # surface side, list ordered fit -> surface
        for j, k in enumerate(range(kf, n)):
            y[:, k] = os_[j] @ c[2:] * (cum2[j] / cum2[0])
        x = self.grid
        dy = np.einsum('kij,jk->ik', self._Amat(self._coeffs(x), w2), y)
        c1 = b('c1', x); U = b('U', x)
        dc1 = c1 * (3 - U) / x
        xl1 = x ** (l - 1)
        xi_r = xl1 * y[0]
        dxi_r = (l - 1) * x ** (l - 2) * y[0] + xl1 * dy[0]
        if l == 0:
            xi_h = np.zeros_like(xi_r); dxi_h = np.zeros_like(xi_r)
        else:
            xi_h = xl1 * y[1] / (c1 * w2)
            dxi_h = ((l - 1) * x ** (l - 2) * y[1] + xl1 * dy[1]) / (c1 * w2) - xi_h * dc1 / c1
        return x, xi_r, xi_h, dxi_r, dxi_h, y, sv[-1] / sv[0]

    def mode(self, w, n_pg=None):
        b, l = self.bg, self.l
        x, xi_r, xi_h, dxi_r, dxi_h, y, cond = self.eigenfunction(w)
        rho = b('rho', x)
        N = _trapz(rho * x ** 2 * (xi_r ** 2 + l * (l + 1) * xi_h ** 2), x)
        D = _trapz(rho * x ** (l + 1) * (xi_r + (l + 1) * xi_h), x) if l >= 1 else 0.0
        s = np.sign(xi_r[-1]) or 1.0
        if n_pg is None:
            n_pg = eckart_order(x, xi_r, xi_h, l)
        return Mode(l=l, n_pg=n_pg, omega=w, x=x, xi_r=s * xi_r, xi_h=s * xi_h, dxi_r=s * dxi_r,
                    dxi_h=s * dxi_h, norm=N, overlap=s * D)


def eckart_order(x, xi_r, xi_h, l):
    """Eckart-Scuflaire-Osaki radial order from the (xi_r, xi_h) phase diagram.

    n_pg = sum over nodes of xi_r of sign(xi_h * dxi_r/dx) style winding; implemented as the
    standard: each zero of xi_r counts +1 if xi_h changes sign appropriately (p-like) else -1.
    """
    if l == 0:
        z = np.flatnonzero(np.sign(xi_r[1:]) != np.sign(xi_r[:-1]))
        return len(z) + 1
    n = 0
    for i in np.flatnonzero(np.sign(xi_r[1:]) != np.sign(xi_r[:-1])):
        if x[i] < 1e-3:
            continue
        # direction of the zero crossing in the (xi_r, xi_h) plane
        dxr = xi_r[i + 1] - xi_r[i]
        n += 1 if np.sign(dxr) == -np.sign(xi_h[i] + xi_h[i + 1]) else -1
    return n


# ----------------------------------------------------------------------------- GYRE input
def gyre_frequencies(star_dir, l):
    """(n_pg, omega) from GYRE summary files: summary.h5 (l=2), summary.l{l}.h5 otherwise."""
    import os
    import h5py
    f = os.path.join(star_dir, 'summary.h5' if l == 2 else f'summary.l{l}.h5')
    with h5py.File(f, 'r') as h:
        n = np.asarray(h['n_pg'][:], int)
        om = h['omega'][:]
        om = np.asarray(om['re'] if om.dtype.names else om, float)
    o = np.argsort(om)
    return n[o], om[o]


def gyre_detail(star_dir, l, n):
    import os
    import h5py
    with h5py.File(os.path.join(star_dir, f'detail.l{l}.n{n:+d}.h5'), 'r') as h:
        g = lambda k: np.asarray(h[k][:]['re'] if h[k][:].dtype.names else h[k][:], float)
        return dict(x=g('x'), xi_r=g('xi_r'), xi_h=g('xi_h'), rho=g('rho'))


def modes_from_gyre(bg, star_dir, l, n_list, sub=4, check=True):
    """Eigenfunctions (with ODE-consistent derivatives) for the GYRE modes n_list, by refining each GYRE
    frequency with the shooting solver. Returns list of Mode and the shape overlap with GYRE's own xi."""
    s = ModeSolver(bg, l, sub=sub)
    npg, om = gyre_frequencies(star_dir, l)
    out, info = [], []
    for n in n_list:
        w0 = float(om[npg == n][0])
        try:
            w = brentq(s.discriminant, w0 * (1 - 2e-3), w0 * (1 + 2e-3), xtol=1e-13, rtol=1e-13)
        except ValueError:
            w = brentq(s.discriminant, w0 * (1 - 1e-2), w0 * (1 + 1e-2), xtol=1e-13, rtol=1e-13)
        md = s.mode(w, n_pg=n)
        if check:
            d = gyre_detail(star_dir, l, n)
            xr = np.interp(d['x'], md.x, md.xi_r); xh = np.interp(d['x'], md.x, md.xi_h)
            L = l * (l + 1)
            ip = lambda a1, b1, a2, b2: _trapz(d['rho'] * d['x'] ** 2 * (a1 * a2 + L * b1 * b2), d['x'])
            ov = ip(xr, xh, d['xi_r'], d['xi_h']) / np.sqrt(ip(xr, xh, xr, xh) * ip(d['xi_r'], d['xi_h'], d['xi_r'], d['xi_h']))
            info.append((n, w0, w, abs(ov)))
        out.append(md)
    return out, info

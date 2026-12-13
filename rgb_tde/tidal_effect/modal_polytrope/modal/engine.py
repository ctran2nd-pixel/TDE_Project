r"""Nonlinear Galerkin dynamics of the displacement written in a mode basis.

    x(a, t) = a + xi(a, t),   xi = sum_alpha c_alpha(t) xi_alpha(a)

Lagrangian  L = 1/2 c_dot . M . c_dot - E_th[c] - W[c] - V_tide[c],   M_ab = int xi_a . xi_b dm

    M c_ddot = F_p + F_g + F_t
    F_p,a = int (P/rho) tr(J^{-1} grad xi_a) dm         (adiabatic: P = P0 (det J)^{-G1}, rho = rho0/det J)
    F_g,a = int g(x) . xi_a dm                          (self-gravity of the deformed body, FFT Poisson)
    F_t,a = - int (T x) . xi_a dm                       (quadrupole tide)

In the small-amplitude limit F_p + F_g = -K c with K = diag(omega^2) M for exact eigenmodes: the linear
stage of pertde is recovered mode by mode.  This is checked numerically (``linear_stiffness``).

Self-gravity uses the affine-normalised frame y = A^{-1} x, A A^T = <x x^T>/<a a^T>, where the body stays
close to a ball even when it is a long stream; the Green's function 1/|A y| is applied by zero-padded FFT.
Units: G = M_star = R_star = 1.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from numpy.polynomial.legendre import leggauss


def sphere_quadrature(bg, n_r=40, n_mu=20, n_phi=40, radial='r'):
    """Product Gauss quadrature on the unit ball, mass weights m_i (sum 1).

    radial='r': Gauss-Legendre in r with weight rho r^2 dr (fine for polytropes).
    radial='mass': Gauss-Legendre in u = m(r)^(1/3), so nodes follow the mass (centrally concentrated stars).
    """
    xr, wr = leggauss(n_r)
    if radial == 'composite':
        # piecewise Gauss-Legendre in r: dense in the core (g modes) and in the envelope (p modes)
        edges = np.array([0, 0.05, 0.12, 0.22, 0.35, 0.5, 0.65, 0.78, 0.88, 0.95, 0.985, 1.0]) * bg.x[-1]
        k = max(4, n_r // (len(edges) - 1))
        xg, wg = leggauss(k)
        r = np.concatenate([0.5 * (b - a) * xg + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
        wr = np.concatenate([0.5 * (b - a) * wg for a, b in zip(edges[:-1], edges[1:])])
        mu, wmu = leggauss(n_mu)
        phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi; wphi = np.full(n_phi, 2 * np.pi / n_phi)
        R, MU, PH = np.meshgrid(r, mu, phi, indexing='ij')
        W = (wr * bg('rho', r) * r ** 2)[:, None, None] * wmu[None, :, None] * wphi[None, None, :]
        s_ = np.sqrt(1 - MU ** 2)
        a = np.stack([R * s_ * np.cos(PH), R * s_ * np.sin(PH), R * MU], -1).reshape(-1, 3)
        return a, W.ravel()
    if radial == 'mass':
        u = 0.5 * (xr + 1); wu = 0.5 * wr
        mtab = bg.m / bg.m[-1]
        r = np.interp(u ** 3, mtab, bg.x)
        W = (wu * 3 * u ** 2)[:, None, None]
        mu, wmu = leggauss(n_mu)
        phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi; wphi = np.full(n_phi, 2 * np.pi / n_phi)
        R, MU, PH = np.meshgrid(r, mu, phi, indexing='ij')
        W = W * wmu[None, :, None] * wphi[None, None, :] / (4 * np.pi)
        s = np.sqrt(1 - MU ** 2)
        a = np.stack([R * s * np.cos(PH), R * s * np.sin(PH), R * MU], -1).reshape(-1, 3)
        return a, W.ravel()
    r = 0.5 * (xr + 1) * bg.x[-1]; wr = 0.5 * wr * bg.x[-1]
    mu, wmu = leggauss(n_mu)
    phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi; wphi = np.full(n_phi, 2 * np.pi / n_phi)
    R, MU, PH = np.meshgrid(r, mu, phi, indexing='ij')
    W = (wr * bg('rho', r) * r ** 2)[:, None, None] * wmu[None, :, None] * wphi[None, None, :]
    s = np.sqrt(1 - MU ** 2)
    a = np.stack([R * s * np.cos(PH), R * s * np.sin(PH), R * MU], -1).reshape(-1, 3)
    m = W.ravel()
    return a, m


class ModalModel:
    def __init__(self, bg, basis, n_r=40, n_mu=20, n_phi=40, ngrav=64, workers=4,
                 subtract_equilibrium=True, radial='r', split_gravity=False, deposit_pow=0):
        self.bg, self.basis = bg, basis
        self.split = split_gravity
        self.dep = None
        if deposit_pow:
            # dense equal-mass Sobol sample used only to deposit mass for the Poisson solve (no self-force)
            from scipy.stats import qmc
            rr = np.linspace(0, bg.x[-1], 20001); mr = np.interp(rr, bg.x, bg.m) / bg.m[-1]
            u = qmc.Sobol(3, scramble=True, seed=11).random_base2(deposit_pow)
            rd = np.interp(u[:, 0], mr, rr); ct = 2 * u[:, 1] - 1; st = np.sqrt(1 - ct ** 2); ph = 2 * np.pi * u[:, 2]
            ad = np.stack([rd * st * np.cos(ph), rd * st * np.sin(ph), rd * ct], 1)
            XId, _ = basis.evaluate(ad, grad=False)
            self.dep = dict(a=ad, XI=XId.astype(np.float32), m=np.full(len(ad), 1.0 / len(ad)))
        a, m = sphere_quadrature(bg, n_r, n_mu, n_phi, radial=radial)
        self.mass_raw = m.sum()
        self.a, self.m = a, m / m.sum()
        r = np.linalg.norm(a, axis=1)
        self.P0 = bg('P', r); self.rho0 = bg('rho', r); self.G1 = bg('G1', r)
        self.p0r0 = self.P0 / self.rho0
        self.XI, self.DXI = basis.evaluate(a)
        mw = self.m
        self.M = np.einsum('i,aik,bik->ab', mw, self.XI, self.XI)
        self.Minv = np.linalg.inv(self.M)
        self.S = np.einsum('i,aik,il->akl', mw, self.XI, a)                 # int xi_a,k a_l dm
        self.Mt = np.einsum('i,aik,bil->abkl', mw, self.XI, self.XI)        # int xi_a,k xi_b,l dm
        self.ng, self.workers = ngrav, workers
        self._rng = np.random.default_rng(1)
        self._cellsamp = self._rng.uniform(-0.5, 0.5, size=(4000, 3))
        self.a2 = np.einsum('i,ik,il->kl', mw, a, a)
        self.F0 = np.zeros(len(basis))
        self.selfgrav = True
        if subtract_equilibrium:
            self.F0 = self.internal_force(np.zeros(len(basis)))

    # ------------------------------------------------------------------ fields
    def xi(self, c):
        return np.einsum('a,aik->ik', c, self.XI)

    def J(self, c):
        return np.eye(3)[None] + np.einsum('a,aikl->ikl', c, self.DXI)

    # ------------------------------------------------------------------ forces
    def pressure_force(self, c, J=None, det_floor=0.0):
        """F_a = int (P/rho) tr(J^{-1} grad xi_a) dm = int (P0/rho0) det^{-G1} tr(cof(J)^T grad xi_a) dm.

        Written with the cofactor matrix (cof = det J^{-T}), which stays finite through det J = 0; with
        det_floor > 0 the factor det^{-G1} is capped at det_floor^{-G1} where a layer is squeezed or folded.
        """
        J = self.J(c) if J is None else J
        r0, r1, r2 = J[:, 0, :], J[:, 1, :], J[:, 2, :]
        cof = np.stack([np.cross(r1, r2), np.cross(r2, r0), np.cross(r0, r1)], 1)   # cof[k,l] = d det / d J[k,l]
        det = np.einsum('ik,ik->i', r0, cof[:, 0, :])
        dcap = np.maximum(det, det_floor) if det_floor > 0 else np.abs(det)
        w = self.m * self.p0r0 * dcap ** (-self.G1)
        if getattr(self, 'fold_off', False) and det_floor > 0:
            # folded elements carry no pressure: switch it off linearly between det = +floor and det = -floor
            w = w * np.clip((det + det_floor) / (2 * det_floor), 0.0, 1.0)
        return np.einsum('i,ikl,aikl->a', w, cof, self.DXI), det

    def frame(self, x):
        if getattr(self, 'fixed_frame', False):
            return np.eye(3)
    
        X2 = np.einsum('i,ik,il->kl', self.m, x, x)
    
        try:
            ev, U = np.linalg.eigh(X2)
        except np.linalg.LinAlgError:
            print("\nFAILED EIGENVALUE DECOMPOSITION")
            print("X2 finite:", np.isfinite(X2).all())
            print("X2 max absolute value:", np.nanmax(np.abs(X2)))
            print("X2 matrix:\n", X2)
            print("Input x finite:", np.isfinite(x).all())
            print("Input x max absolute value:", np.nanmax(np.abs(x)))
            raise
    
        s = np.trace(self.a2) / 3
        A = U @ np.diag(np.sqrt(np.maximum(ev, 1e-30) / s)) @ U.T
        return A

    def _deposit_and_solve(self, ys, L, n, A, ker_hat, masses=None):
        masses = self.m if masses is None else masses
        d = 2 * L / (n - 1)
        s_ = (ys + L) / d; i0 = np.clip(np.floor(s_).astype(int), 0, n - 2); f = s_ - i0
        rho = np.zeros(n ** 3); ws = []
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    w = wx * wy * wz; ws.append((dx, dy, dz, w))
                    idx = ((i0[:, 0] + dx) * n + (i0[:, 1] + dy)) * n + (i0[:, 2] + dz)
                    rho += np.bincount(idx, weights=masses * w, minlength=n ** 3)
        rho = rho.reshape(n, n, n)
        sh = (2 * n,) * 3
        phi = -sfft.irfftn(sfft.rfftn(rho, s=sh, workers=self.workers) * ker_hat, s=sh,
                           workers=self.workers)[:n, :n, :n]
        return np.stack(np.gradient(phi, d), -1), (i0, ws)

    @staticmethod
    def _interp(gy, i0, ws):
        gi = np.zeros((len(i0), 3))
        for dx, dy, dz, w in ws:
            gi += w[:, None] * gy[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return gi

    def _cic_weights(self, y, L, n):
        d = 2 * L / (n - 1)
        s_ = (y + L) / d; j0 = np.clip(np.floor(s_).astype(int), 0, n - 2); f = s_ - j0
        ws = []
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    ws.append((dx, dy, dz, wx * wy * wz))
        return j0, ws

    def gravity(self, x, c=None):
        A = self.frame(x)
        Ai = np.linalg.inv(A); y = x @ Ai.T
        n = self.ng
        if self.dep is not None:
            xd = self.dep['a'] + (np.einsum('a,aik->ik', c.astype(np.float32), self.dep['XI']) if c is not None else 0.0)
            yd = xd @ Ai.T; yad = self.dep['a'] @ Ai.T
            L = 1.08 * max(np.abs(y).max(), np.abs(yd).max(), np.abs(yad).max())
            d = 2 * L / (n - 1)
            k = np.concatenate([np.arange(0, n), np.arange(-n, 0)]) * d
            Yg = np.stack(np.meshgrid(k, k, k, indexing='ij'), -1)
            Rk = np.linalg.norm(Yg @ A.T, axis=-1); Rk[0, 0, 0] = 1.0
            ker = 1.0 / Rk
            ker[0, 0, 0] = np.mean(1.0 / np.linalg.norm((self._cellsamp * d) @ A.T, axis=1))
            ker_hat = sfft.rfftn(ker, workers=self.workers)
            j0, ws = self._cic_weights(y, L, n)
            gy, _ = self._deposit_and_solve(yd, L, n, A, ker_hat, masses=self.dep['m'])
            g = -self._interp(gy, j0, ws) @ Ai
            if self.split:
                gya, _ = self._deposit_and_solve(yad, L, n, A, ker_hat, masses=self.dep['m'])
                r = np.linalg.norm(x, axis=1)
                m0 = np.interp(r, self.bg.x, self.bg.m / self.bg.m[-1], right=1.0)
                g = g + (-(m0 / np.maximum(r, 1e-6) ** 3)[:, None] * x) - (-self._interp(gya, j0, ws) @ Ai)
            return g, None
        ya = self.a @ Ai.T if self.split else None
        L = 1.08 * max(np.abs(y).max(), np.abs(ya).max() if self.split else 0.0)
        d = 2 * L / (n - 1)
        k = np.concatenate([np.arange(0, n), np.arange(-n, 0)]) * d
        Yg = np.stack(np.meshgrid(k, k, k, indexing='ij'), -1)
        Rk = np.linalg.norm(Yg @ A.T, axis=-1)
        Rk[0, 0, 0] = 1.0
        ker = 1.0 / Rk
        ker[0, 0, 0] = np.mean(1.0 / np.linalg.norm((self._cellsamp * d) @ A.T, axis=1))
        ker_hat = sfft.rfftn(ker, workers=self.workers)
        gy, (i0, ws) = self._deposit_and_solve(y, L, n, A, ker_hat)
        g = -self._interp(gy, i0, ws) @ Ai
        if self.split:
            # same grid, undeformed star: its FFT error at the same points is subtracted, exact g0 added
            gya, _ = self._deposit_and_solve(ya, L, n, A, ker_hat)
            s_ = (y + L) / d; j0 = np.clip(np.floor(s_).astype(int), 0, n - 2); f = s_ - j0
            ws2 = []
            for dx in (0, 1):
                wx = f[:, 0] if dx else 1 - f[:, 0]
                for dy in (0, 1):
                    wy = f[:, 1] if dy else 1 - f[:, 1]
                    for dz in (0, 1):
                        wz = f[:, 2] if dz else 1 - f[:, 2]
                        ws2.append((dx, dy, dz, wx * wy * wz))
            g_undef_fft = -self._interp(gya, j0, ws2) @ Ai
            r = np.linalg.norm(x, axis=1)
            m0 = np.interp(r, self.bg.x, self.bg.m / self.bg.m[-1], right=1.0)
            g0 = -(m0 / np.maximum(r, 1e-6) ** 3)[:, None] * x
            g = g + g0 - g_undef_fft
        return g, None

    def gravity_force(self, c, x=None):
        x = self.a + self.xi(c) if x is None else x
        if getattr(self, 'background_gravity_only', False):
            r = np.linalg.norm(x, axis=1)
            m0 = np.interp(r, self.bg.x, self.bg.m / self.bg.m[-1], right=1.0)
            g = -(m0 / np.maximum(r, 1e-6) ** 3)[:, None] * x
            return np.einsum('i,ik,aik->a', self.m, g, self.XI)
        g, _ = self.gravity(x, c)
        return np.einsum('i,ik,aik->a', self.m, g, self.XI)

    def internal_force(self, c, det_floor=0.0, parts=False):
        Fp, det = self.pressure_force(c, det_floor=det_floor)
        Fg = self.gravity_force(c) if self.selfgrav else np.zeros_like(Fp)
        return (Fp, Fg, det) if parts else Fp + Fg

    def tidal_force(self, c, T):
        return -(np.einsum('kl,akl->a', T, self.S) + np.einsum('kl,abkl,b->a', T, self.Mt, c))

    def linear_stiffness(self, delta=1e-4, idx=None):
        nb = len(self.basis)
        idx = range(nb) if idx is None else idx
        K = np.zeros((nb, nb))
        for b in idx:
            e = np.zeros(nb); e[b] = delta
            K[:, b] = -(self.internal_force(e) - self.internal_force(-e)) / (2 * delta)
        return K

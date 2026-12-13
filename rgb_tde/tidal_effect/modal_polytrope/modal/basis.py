r"""Vector basis fields built from stellar oscillation eigenfunctions.

Polar field of degree l, built from a solid harmonic P(a) (homogeneous harmonic polynomial of degree l):

    xi = xi_r(r) Y n + xi_h(r) r grad Y ,   Y = P(a)/r^l
       = h1(r) P(a) a + h2(r) grad P(a),
    h1 = (xi_r - l xi_h)/r^{l+1},   h2 = xi_h / r^{l-1}

    d_l xi_k = h1' (a_l/r) P a_k + h1 (d_l P a_k + P delta_kl) + h2' (a_l/r) d_k P + h2 d_k d_l P

Toroidal field (no restoring force in a non-rotating star, so its radial profile is a free choice):

    xi = h(r) a x grad P
    d_l xi_k = h' (a_l/r) (a x grad P)_k + h [eps_kln d_n P + eps_kmn a_m d_n d_l P]

Only fields that are symmetric under z -> -z are kept (orbit in the x-y plane): polar with P even in z,
toroidal with P odd in z.  Cartesian form: no poles, no coordinate singularities.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

_X, _Y, _Z = sp.symbols('x y z', real=True)
_R2 = _X ** 2 + _Y ** 2 + _Z ** 2

#: solid harmonics, z-even (polar) and z-odd (toroidal) members
POLAR_HARMONICS = {
    0: [sp.Integer(1)],
    2: [_X ** 2 - _Y ** 2, 2 * _X * _Y, 2 * _Z ** 2 - _X ** 2 - _Y ** 2],
    4: [35 * _Z ** 4 - 30 * _Z ** 2 * _R2 + 3 * _R2 ** 2,
        (_X ** 2 - _Y ** 2) * (7 * _Z ** 2 - _R2),
        2 * _X * _Y * (7 * _Z ** 2 - _R2),
        _X ** 4 - 6 * _X ** 2 * _Y ** 2 + _Y ** 4,
        4 * (_X ** 3 * _Y - _X * _Y ** 3)],
}
TOROIDAL_HARMONICS = {
    1: [_Z],
    3: [_Z * (5 * _Z ** 2 - 3 * _R2), _Z * (_X ** 2 - _Y ** 2), 2 * _X * _Y * _Z],
}


def _poly_funcs(P):
    for v in (_X, _Y, _Z):
        assert sp.simplify(sp.diff(P, _X, 2) + sp.diff(P, _Y, 2) + sp.diff(P, _Z, 2)) == 0
    grad = [sp.diff(P, v) for v in (_X, _Y, _Z)]
    hess = [[sp.diff(g, v) for v in (_X, _Y, _Z)] for g in grad]
    f = sp.lambdify((_X, _Y, _Z), P, 'numpy')
    fg = sp.lambdify((_X, _Y, _Z), grad, 'numpy')
    fh = sp.lambdify((_X, _Y, _Z), hess, 'numpy')

    def ev(a):
        x, y, z = a[:, 0], a[:, 1], a[:, 2]
        n = len(x)
        p = np.broadcast_to(np.asarray(f(x, y, z), float), (n,)).copy()
        g = np.stack([np.broadcast_to(np.asarray(c, float), (n,)) for c in fg(x, y, z)], 1)
        h = np.stack([np.stack([np.broadcast_to(np.asarray(c, float), (n,)) for c in row], 1)
                      for row in fh(x, y, z)], 1)
        return p, g, h
    return ev


@dataclass
class RadialProfile:
    """Tabulated (h1, h1', h2, h2') or (h, h') on a radial grid."""
    r: np.ndarray
    h1: np.ndarray
    dh1: np.ndarray
    h2: np.ndarray
    dh2: np.ndarray

    def __call__(self, r):
        return tuple(np.interp(r, self.r, v) for v in (self.h1, self.dh1, self.h2, self.dh2))


def _regular_near_centre(r, f, l_even_power=2, r_fit=(0.03, 0.08), r_cut=0.03):
    """Replace f near r = 0 by a fit A + B r^2 (removes cancellation noise); return f, f'."""
    m = (r > r_fit[0]) & (r < r_fit[1])
    B, A = np.polyfit(r[m] ** 2, f[m], 1)
    f = f.copy()
    df = np.gradient(f, r)
    inner = r < r_cut
    f[inner] = A + B * r[inner] ** 2
    df[inner] = 2 * B * r[inner]
    return f, df


def polar_profile(mode) -> RadialProfile:
    """h1 = (xi_r - l xi_h)/r^{l+1}, h2 = xi_h/r^{l-1}; derivatives from the ODE-consistent dxi.

    Near r = 0 the numerator of h1 cancels like r^2; inside r_cut (5x smaller than the first node of
    xi_r, at most 0.03) h1 and h2 are replaced by a fit A + B r^2 taken just outside r_cut.
    """
    l, r = mode.l, mode.x
    keep = r > 0
    r = r[keep]; xr = mode.xi_r[keep]; xh = mode.xi_h[keep]; dxr = mode.dxi_r[keep]; dxh = mode.dxi_h[keep]
    h1 = (xr - l * xh) / r ** (l + 1)
    dh1 = (dxr - l * dxh) / r ** (l + 1) - (l + 1) * h1 / r
    if l > 0:
        h2 = xh / r ** (l - 1)
        dh2 = dxh / r ** (l - 1) - (l - 1) * h2 / r
    else:
        h2 = np.zeros_like(r); dh2 = np.zeros_like(r)
    # only h1 suffers cancellation (numerator ~ r^2 relative); regularise it inside a small r_cut, well inside
    # any node of xi_r or xi_h. h2 needs no treatment.
    zr = r[np.flatnonzero(np.sign(xr[1:]) != np.sign(xr[:-1]))]
    zh = r[np.flatnonzero(np.sign(xh[1:]) != np.sign(xh[:-1]))] if l > 0 else np.array([])
    nodes = np.concatenate([zr, zh]); nodes = nodes[nodes > 1e-3]
    r_cut = min(0.003, 0.1 * nodes.min()) if len(nodes) else 0.003
    m = (r > r_cut) & (r < 2.5 * r_cut)
    inner = r <= r_cut
    if m.sum() >= 3:
        B, A = np.polyfit(r[m] ** 2, h1[m], 1)
        h1[inner] = A + B * r[inner] ** 2
        dh1[inner] = 2 * B * r[inner]
    return RadialProfile(r, h1, dh1, h2, dh2)


def toroidal_profile(power: int) -> RadialProfile:
    r = np.linspace(0, 1, 2001)
    h = r ** power
    dh = power * r ** (power - 1) if power > 0 else np.zeros_like(r)
    return RadialProfile(r, h, dh, np.zeros_like(r), np.zeros_like(r))


@dataclass
class BasisField:
    kind: str            # 'polar' | 'toroidal'
    l: int
    harmonic: int        # index into the harmonic list
    label: str
    profile: RadialProfile
    omega: float = 0.0   # eigenfrequency (0 for toroidal)


@dataclass
class Basis:
    fields: list = field(default_factory=list)

    def __len__(self):
        return len(self.fields)

    def evaluate(self, a, grad=True):
        """Return xi (nb, N, 3) and grad xi (nb, N, 3, 3) with grad[k, l] = d xi_k / d a_l."""
        r = np.linalg.norm(a, axis=1)
        rs = np.maximum(r, 1e-12)
        nhat = a / rs[:, None]
        cache = {}
        nb, N = len(self.fields), len(a)
        XI = np.zeros((nb, N, 3)); DXI = np.zeros((nb, N, 3, 3)) if grad else None
        eye = np.eye(3)
        eps = np.zeros((3, 3, 3))
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
        for i, bf in enumerate(self.fields):
            key = (bf.kind, bf.l, bf.harmonic)
            if key not in cache:
                H = POLAR_HARMONICS if bf.kind == 'polar' else TOROIDAL_HARMONICS
                cache[key] = _poly_funcs(H[bf.l][bf.harmonic])(a)
            P, gP, HP = cache[key]
            h1, dh1, h2, dh2 = bf.profile(r)
            if bf.kind == 'polar':
                XI[i] = h1[:, None] * P[:, None] * a + h2[:, None] * gP
                if not grad:
                    continue
                DXI[i] = (dh1[:, None, None] * P[:, None, None] * a[:, :, None] * nhat[:, None, :]
                          + h1[:, None, None] * (a[:, :, None] * gP[:, None, :] + P[:, None, None] * eye)
                          + dh2[:, None, None] * gP[:, :, None] * nhat[:, None, :]
                          + h2[:, None, None] * HP)
            else:
                t = np.cross(a, gP)
                XI[i] = h1[:, None] * t
                if not grad:
                    continue
                DXI[i] = (dh1[:, None, None] * t[:, :, None] * nhat[:, None, :]
                          + h1[:, None, None] * (np.einsum('kln,in->ikl', eps, gP)
                                                 + np.einsum('kmn,im,inl->ikl', eps, a, HP)))
        return XI, DXI


def build_basis(bg, n_modes: dict, toroidal: dict, sub=4, w_max=60.0):
    """n_modes: {l: K} keeps the K lowest-frequency polar modes of degree l (for each z-even harmonic).
    toroidal: {l: [powers]} radial profiles r^power for the z-odd toroidal harmonics."""
    from .modes import ModeSolver
    fields, spectra = [], {}
    for l, K in n_modes.items():
        s = ModeSolver(bg, l, sub=sub)
        grid = np.linspace(0.3, w_max, 1200)
        roots, _ = s.scan(grid)
        roots = roots[:K]
        if len(roots) < K:
            raise RuntimeError(f"found only {len(roots)} l={l} modes below w={w_max}")
        modes = [s.mode(w) for w in roots]
        spectra[l] = modes
        for k, md in enumerate(modes):
            prof = polar_profile(md)
            for h in range(len(POLAR_HARMONICS[l])):
                fields.append(BasisField('polar', l, h, f'l{l}h{h}k{k}', prof, omega=md.omega))
    for l, powers in toroidal.items():
        for p in powers:
            prof = toroidal_profile(p)
            for h in range(len(TOROIDAL_HARMONICS[l])):
                fields.append(BasisField('toroidal', l, h, f't{l}h{h}p{p}', prof))
    return Basis(fields), spectra


def poly_profile(h1_pows=(), h1_coef=(), h2_pows=(), h2_coef=()):
    """Polar profile with polynomial h1(r) = sum c r^p, h2(r) = sum c r^p (p even)."""
    r = np.linspace(0, 1, 4001)
    h1 = sum(c * r ** p for p, c in zip(h1_pows, h1_coef)) + 0 * r
    dh1 = sum(c * p * r ** (p - 1) if p > 0 else 0 * r for p, c in zip(h1_pows, h1_coef)) + 0 * r
    h2 = sum(c * r ** p for p, c in zip(h2_pows, h2_coef)) + 0 * r
    dh2 = sum(c * p * r ** (p - 1) if p > 0 else 0 * r for p, c in zip(h2_pows, h2_coef)) + 0 * r
    return RadialProfile(r, h1, dh1, h2, dh2)


#: the cubic-model function space, z-even sector: (l, label, profile)
POLY_FIELDS = [
    (0, 'a', dict(h1_pows=(0,), h1_coef=(1.0,))),
    (0, 'r2a', dict(h1_pows=(2,), h1_coef=(1.0,))),
    (2, 'gradP', dict(h2_pows=(0,), h2_coef=(0.5,))),          # affine traceless stretch
    (2, 'Pa', dict(h1_pows=(0,), h1_coef=(1.0,))),
    (2, 'r2gradP', dict(h2_pows=(2,), h2_coef=(1.0,))),
    (4, 'gradP', dict(h2_pows=(0,), h2_coef=(1.0,))),
]


def build_basis_from_modes(modes_by_l, n_by_l, toroidal, poly=False, poly_only=False):
    """modes_by_l: {l: [Mode]} (e.g. from modes_from_gyre); n_by_l: {l: [n_pg to keep]}.
    poly=True appends the cubic-model polynomial fields; poly_only=True uses only those (+ toroidal)."""
    fields = []
    if not poly_only:
        for l, keep in n_by_l.items():
            for md in modes_by_l[l]:
                if md.n_pg not in keep:
                    continue
                prof = polar_profile(md)
                for h in range(len(POLAR_HARMONICS[l])):
                    fields.append(BasisField('polar', l, h, f'l{l}h{h}n{md.n_pg:+d}', prof, omega=md.omega))
    if poly or poly_only:
        for l, lab, kw in POLY_FIELDS:
            prof = poly_profile(**kw)
            for h in range(len(POLAR_HARMONICS[l])):
                fields.append(BasisField('polar', l, h, f'poly_l{l}h{h}_{lab}', prof, omega=np.nan))
    for l, powers in toroidal.items():
        for p in powers:
            prof = toroidal_profile(p)
            for h in range(len(TOROIDAL_HARMONICS[l])):
                fields.append(BasisField('toroidal', l, h, f't{l}h{h}p{p}', prof))
    return Basis(fields)

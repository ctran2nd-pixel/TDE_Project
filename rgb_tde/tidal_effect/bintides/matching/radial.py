r"""Radial quadrature for the coupling integrals: Hermite interpolation of the stellar data.

The integrands are products of up to four eigenfunctions (plus a spline for the
self-gravity loads), which a trapezoid rule on GYRE's grid integrates only to
second order -- not enough for high-order g modes, whose second-order energy is
a small difference. Every grid quantity whose derivative is known from the
structure or oscillation equations is therefore interpolated by a cubic
Hermite polynomial on each grid interval, with nodal slopes

* :math:`f'`, :math:`h'` from the oscillation equations (THEORY.md II.5),
* :math:`p_0'=-\rho_0 g`, :math:`M_r'=4\pi r^2\rho_0` (hydrostatics, mass),
* :math:`\rho_0'` from GYRE's :math:`A_s` (``drho="gyre"``) or, as a
  sensitivity test, from a spline of :math:`\rho_0` itself (``"structural"``),

and the rest (:math:`\Gamma_1`, the EOS derivatives) by a cubic spline per
smooth segment. Integrals then use Gauss--Legendre points inside every interval
(``scheme="gauss"``) or, for independent checks, the trapezoid rule on an
equally subdivided grid (``scheme="trapezoid"``). Zero-width intervals
(density interfaces) carry no points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .profiles import ModeDerivatives, ModeFunctions, _over_r


@dataclass(frozen=True, eq=False)
class RadialData:
    r"""Everything the coupling integrals need, at quadrature points ``r`` with weights ``w``
    (which include :math:`r^2`): background, EOS derivatives and the mode functions.

    ``factors`` is :math:`(f',h',f/r,h/r)`, shape ``(4, N, n)``. ``surface`` holds
    :math:`R,\rho_0(R),\rho_0'(R)` and the background surface gravity.  ``interfaces``
    retains the two material-side limits at duplicate GYRE radii.
    """

    r: np.ndarray
    w: np.ndarray
    rho: np.ndarray
    drho: np.ndarray
    pressure: np.ndarray
    gamma1: np.ndarray
    dgamma1: np.ndarray
    d2gamma1: np.ndarray
    gravity: np.ndarray
    As: np.ndarray
    f: np.ndarray
    h: np.ndarray
    factors: np.ndarray
    surface: dict
    n_pg: np.ndarray
    omega: np.ndarray
    # Material interfaces, in increasing-radius order.  Every entry records
    # the one-sided density and radial-displacement limits.  They are needed
    # by the Rayleigh form, whose buoyancy term has a distributional
    # contribution at a density jump; quadrature points intentionally omit
    # the zero-width interval itself.
    interfaces: tuple[dict, ...] = ()

    @property
    def n_modes(self) -> int:
        return int(self.n_pg.size)

    def subset(self, index) -> "RadialData":
        """The same data for a subset of the modes (``index`` into the mode axis)."""
        idx = np.atleast_1d(index)
        kw = dict(vars(self))
        surface = dict(self.surface, factors=self.surface["factors"][:, idx])
        interfaces = tuple(
            dict(interface, f_inner=np.asarray(interface["f_inner"])[idx],
                 f_outer=np.asarray(interface["f_outer"])[idx])
            for interface in self.interfaces)
        kw.update(f=self.f[idx], h=self.h[idx], factors=self.factors[:, idx],
                  n_pg=self.n_pg[idx], omega=self.omega[idx], surface=surface,
                  interfaces=interfaces)
        return RadialData(**kw)


def _hermite(y0, y1, s0, s1, dx, t):
    """Cubic Hermite value and derivative on intervals: arrays broadcast as (..., n_int, n_t)."""
    t2, t3 = t * t, t * t * t
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
    d00, d10, d01, d11 = 6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t
    val = h00 * y0 + h10 * dx * s0 + h01 * y1 + h11 * dx * s1
    der = (d00 * y0 + d01 * y1) / dx + d10 * s0 + d11 * s1
    return val, der


def _nodes(scheme: str, points: int):
    """Positions in [0, 1] and weights per unit interval length."""
    if scheme == "gauss":
        x, w = np.polynomial.legendre.leggauss(points)
        return 0.5 * (x + 1), 0.5 * w
    if scheme == "trapezoid":                           # both ends: shared nodes get half weight twice
        t = np.linspace(0, 1, points + 1)
        w = np.full(points + 1, 1.0 / points)
        w[[0, -1]] *= 0.5
        return t, w
    raise ValueError(f"unknown quadrature scheme {scheme!r}")


def refine(modes: ModeFunctions, derivs: ModeDerivatives, scheme: str = "gauss", points: int = 4,
           drho: str = "gyre", dgamma1=None, d2gamma1=None) -> RadialData:
    """Interpolate the background and mode functions onto quadrature points (module docstring).

    ``dgamma1``, ``d2gamma1``: EOS derivatives on the background grid (default 0).
    """
    b = modes.background
    r = b.r
    zero = np.zeros_like(r)
    eos = {"gamma1": b.gamma1, "As": b.As,
           "dgamma1": zero if dgamma1 is None else np.asarray(dgamma1, dtype=float),
           "d2gamma1": zero if d2gamma1 is None else np.asarray(d2gamma1, dtype=float)}
    if drho == "gyre":
        slope_rho = _over_r(b.rho * b.dlnrho_dlnr(), r)
        slope_rho[0] = 0.0
    elif drho == "structural":
        slope_rho = np.zeros_like(r)
        for seg in b.segments:
            slope_rho[seg] = CubicSpline(r[seg], b.rho[seg])(r[seg], 1)
    else:
        raise ValueError(f"unknown drho choice {drho!r}")
    hermite = {"rho": (b.rho, slope_rho), "pressure": (b.pressure, -b.rho * b.gravity),
               "Mr": (b.M_r, 4 * np.pi * r**2 * b.rho), "f": (modes.f, derivs.df), "h": (modes.h, derivs.dh)}

    t, wt = _nodes(scheme, points)
    out = {name: [] for name in ("r", "w", "rho", "drho", "pressure", "Mr", "f", "df", "h", "dh",
                                 "gamma1", "As", "dgamma1", "d2gamma1")}
    for seg in b.segments:
        if seg.stop - seg.start < 2:
            continue
        ia = np.arange(seg.start, seg.stop - 1)
        dx = (r[ia + 1] - r[ia])[:, None]
        rq = r[ia, None] + dx * t
        out["r"].append(rq.ravel())
        out["w"].append((dx * wt).ravel())
        for name, (y, s) in hermite.items():
            val, der = _hermite(y[..., ia, None], y[..., ia + 1, None], s[..., ia, None], s[..., ia + 1, None], dx, t)
            out[name].append(val.reshape(val.shape[:-2] + (-1,)))
            if name in ("rho", "f", "h"):
                out["d" + name].append(der.reshape(der.shape[:-2] + (-1,)))
        for name, y in eos.items():
            if seg.stop - seg.start > 2 and name != "As":       # A_s may jump: linear (diagnostics only)
                out[name].append(CubicSpline(r[seg], y[seg])(rq.ravel()))
            else:
                out[name].append(np.interp(rq.ravel(), r[seg], y[seg]))
        if drho == "structural":
            out["drho"][-1] = CubicSpline(r[seg], b.rho[seg])(rq.ravel(), 1)
    cat = {name: np.concatenate(v, axis=-1) for name, v in out.items()}
    rq = cat["r"]
    g = cat["Mr"] / rq**2 if np.all(rq > 0) else np.where(rq > 0, cat["Mr"] / np.where(rq > 0, rq, 1)**2, 0.0)
    factors = np.stack([cat["df"], cat["dh"], _over_r(cat["f"], rq), _over_r(cat["h"], rq)])
    R = float(r[-1])
    surface = dict(R=R, rho=float(b.rho[-1]), drho=float(slope_rho[-1]), gravity=float(b.gravity[-1]),
                   factors=np.stack([derivs.df[:, -1:], derivs.dh[:, -1:], modes.f[:, -1:] / R, modes.h[:, -1:] / R]))
    # A duplicate radius denotes the two material sides of an interface.  Do
    # not collapse these values: the variational buoyancy energy includes a
    # finite delta-function contribution there even though no radial interval
    # has nonzero width.
    interfaces = tuple(
        dict(r=float(r[i]), gravity=float(0.5 * (b.gravity[i] + b.gravity[i + 1])),
             rho_inner=float(b.rho[i]), rho_outer=float(b.rho[i + 1]),
             f_inner=np.array(modes.f[:, i], copy=True), f_outer=np.array(modes.f[:, i + 1], copy=True))
        for i in b.interfaces)
    return RadialData(r=rq, w=cat["w"] * rq**2, rho=cat["rho"], drho=cat["drho"], pressure=cat["pressure"],
                      gamma1=cat["gamma1"], dgamma1=cat["dgamma1"], d2gamma1=cat["d2gamma1"],
                      gravity=g, As=cat["As"], f=cat["f"], h=cat["h"], factors=factors, surface=surface,
                      n_pg=np.array(modes.n_pg), omega=np.array(modes.omega), interfaces=interfaces)

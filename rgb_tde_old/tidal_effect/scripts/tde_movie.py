#!/usr/bin/env python3
r"""Movie of one tidal disruption event in the black hole's frame, computed with :mod:`pertde`.

The whole event is shown in the black hole's equatorial plane
(Boyer--Lindquist :math:`x=r\cos\phi`, :math:`y=r\sin\phi` for Kerr):

1. **Tidal deformation** (stage one of arXiv:2504.16025 / arXiv:2608.19402).
   Equal-mass fluid elements (:func:`pertde.debris.sample_star`) sit at the
   centre of mass plus their linear :math:`\ell=2` displacement
   (:func:`pertde.debris.displacement_field`, physical size, no amplification).
   The displacement lives in the star's parallel-transported frame; it is mapped
   to Boyer--Lindquist offsets with pertde's tetrad, rotated by the Marck angle
   exactly as in :func:`pertde.backends.kerr.debris_constants`,
   :math:`\delta x^\mu=\lambda^\mu{}_i\,\mathsf R(\psi)^i{}_jX^j`.
2. **Disruption** when :math:`E_Q=\gamma|U_{\rm bind}|`.
3. **Free-particle orbits** (stage two). Each element keeps the constants that
   pertde assigns it -- :math:`E+\delta E`, :math:`L_z+\delta L_z` from
   ``debris_constants`` for Kerr, the exact Kepler energy and angular momentum
   for Newtonian -- and moves on the corresponding equatorial geodesic. The
   orbit is integrated in Mino time :math:`\lambda`
   (:math:`d\tau=r^2d\lambda`), where
   :math:`(dr/d\lambda)^2=R(r)` and :math:`d^2r/d\lambda^2=R'(r)/2` with the
   quartic :math:`R(r)=P^2-\Delta[r^2+(L-aE)^2]`, :math:`P=E(r^2+a^2)-aL`,
   :math:`\Delta=r^2-2r+a^2`, so turning points need no special treatment, and
   :math:`dt/d\lambda=(r^2+a^2)P/\Delta-a(aE-L)`,
   :math:`d\phi/d\lambda=aP/\Delta-(aE-L)` (:math:`G=c=M=1`). The Newtonian case
   uses the same scheme with :math:`R(r)=2\varepsilon r^4+2r^3-L^2r^2`. RK4 with
   steps :math:`h=\eta/\sqrt r`. Vertical displacements (and hence
   :math:`\delta\mathcal Q`) are dropped: elements move in the equatorial plane.
   An element whose :math:`R(r)<0` at the start (a second-order inconsistency of
   the linear constants) starts at its turning point. The first return to
   pericentre of every bound element is compared with pertde's
   ``fallback_time`` and recorded in the JSON file.

The view is the black hole's rest frame, centred on the black hole: fixed
while the star approaches and is disrupted, then zooming out (still centred on
the black hole) to keep the bound debris in view. At true scale the star is a
few pixels, so a magnified close-up in the same x-y axes (marked by a white
square in the main view) shows its deformation and early spreading, until the
debris is large enough to be seen in the main view. Colour is each element's specific
orbital energy after disruption, :math:`\varepsilon/\Delta E` with
:math:`\Delta E=MR_\star/R_p^2` (blue bound, red unbound). The bottom-right panel
is the fallback rate :math:`(\dd M/\dd T)/(M_\star/\Delta T)`,
:math:`\Delta T=M/\Delta E^{3/2}`, from the paper's weighted estimator, with a
cursor at the current time.

Time: the clock is Boyer--Lindquist coordinate time from the disruption. Frames
before the disruption are spaced uniformly in orbital azimuth from
:math:`R=` ``--start`` tidal radii; frames after it logarithmically in time up
to ``--days``.

Inputs: a GYRE star from ``$PERTDE_DIR/star-files`` and ``M-gamma.txt``
(default ``~/PerTDE_relatistic``). Outputs: ``figures/tde_movie/<case>.mp4`` and
``<case>.json``. Needs numpy, scipy, matplotlib, h5py (through pertde) and
ffmpeg on ``PATH``; tested with Python 3.9.13, numpy 1.24.4, scipy 1.9.1,
matplotlib 3.8.4. Usage::

    python scripts/tde_movie.py                          # default case
    python scripts/tde_movie.py --preview                # five stills instead
    python scripts/tde_movie.py --Rp 6.2 --spin -0.99    # another orbit
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import ctypes

# One math-library thread per process: the work is split over worker processes,
# and multithreaded BLAS inside each of them oversubscribes the machine.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    # Serve numpy temporaries (tens of MB) from the reused heap instead of fresh
    # mmaps. On this shared machine (transparent huge pages, fragmented memory)
    # every fresh large allocation page-faults slowly and array arithmetic ran
    # ~40x slower without this; it changes speed only, never results.
    _LIBC = ctypes.CDLL("libc.so.6")
    _LIBC.mallopt(-3, 32 * 1024 * 1024)      # M_MMAP_THRESHOLD
    _LIBC.mallopt(-1, 2**31 - 1)             # M_TRIM_THRESHOLD: do not return freed memory
    _LIBC.mallopt(-2, 256 * 1024 * 1024)     # M_TOP_PAD
except OSError:
    pass

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import pertde  # noqa: E402
from pertde import (COMPONENTS, CONSTANTS_PERTDE_LEGACY, Star, UnitSystem,  # noqa: E402
                    find_disruption, gamma_of_mass, quadrupole, threshold_energy,
                    tidal_energy)
from pertde.backends import kerr, kerr_geometry, newtonian  # noqa: E402
from pertde.debris import Fate, delta_epsilon, displacement_field, sample_star  # noqa: E402

STYLE = {
    "font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 14,
    "ytick.labelsize": 14, "legend.fontsize": 14, "lines.linewidth": 2.2,
    "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
}
ENCODERS = (("libx264", ["-preset", "slow", "-crf", "18"]),
            ("libopenh264", ["-b:v", "12M"]),
            ("mpeg4", ["-q:v", "2"]))
WIDTH, HEIGHT, DPI = 1920, 1080, 150


# ----------------------------------------------------------------------
# stage one
# ----------------------------------------------------------------------
@dataclass
class Case:
    star: Star
    units: UnitSystem
    backend: object
    gamma: float
    orbit: object
    field: object
    E_Q: np.ndarray
    disruption: object


def solve_case(star_name: str, pertde_dir: Path, M_bh: float, backend_name: str,
               Rp: float, spin: float, N: int) -> Case:
    """Orbit, tidal field, tidal energy and disruption, as in the paper's runs."""
    star = Star.load(str(pertde_dir / "star-files" / star_name))
    units = UnitSystem(M_bh, star.M_star_g, star.R_star_cm, constants=CONSTANTS_PERTDE_LEGACY)
    backend = kerr if backend_name == "kerr" else newtonian
    gamma = gamma_of_mass(star.M_star_msun, str(pertde_dir / "M-gamma.txt"))
    orb = backend.orbit(Rp=Rp, N=N, spin=spin, mass_ratio=units.mass_ratio)
    field = backend.tidal_field(orb)
    E_Q = tidal_energy(field, quadrupole(star, units, field))
    disr = find_disruption(orb, E_Q, threshold_energy(star, units, gamma))
    return Case(star, units, backend, gamma, orb, field, E_Q, disr)


def amplitudes_at(star: Star, units: UnitSystem, field, taus: np.ndarray) -> np.ndarray:
    r"""Mode amplitudes :math:`q^{(n)}_{ij}(\tau)` at the given times.

    Row :math:`i` of pertde's causal convolution,
    :math:`q_n(\tau_i)=-\sum_{j\le i}w_{ij}G_n(\tau_i-\tau_j)\mathcal E(\tau_j)` with
    :math:`G_n=(\mathcal D_n/\mathcal N_n)\sin(\omega_n\Delta\tau)/\omega_n` and
    trapezoidal weights (half at :math:`j=0` and :math:`j=i`), interpolated
    linearly in :math:`\tau` as ``mode_amplitudes(at_tau=...)`` does (equal to it
    to rounding, without its full N x N history). Shape ``(len(taus), n_modes, 3, 3)``.
    """
    tau = field.orbit.tau
    dt = tau[1] - tau[0]
    omega = units.gyre_omega_to_bh(star.omega)
    coef = star.overlap / star.norm / omega
    E4 = np.stack([field.E[a, b] for a, b in COMPONENTS])          # (4, N)
    rows: dict[int, np.ndarray] = {}

    def row(i: int) -> np.ndarray:                                  # (n_modes, 4)
        if i not in rows:
            if i == 0:
                rows[i] = np.zeros((star.n_modes, 4))
            else:
                w = np.full(i + 1, dt)
                w[0] *= 0.5
                w[i] *= 0.5
                kernel = coef[:, None] * np.sin(np.outer(omega, tau[i] - tau[:i + 1])) * w
                rows[i] = -kernel @ E4[:, :i + 1].T
        return rows[i]

    out = np.zeros((len(taus), star.n_modes, 3, 3))
    for k, t in enumerate(taus):
        if t <= tau[0]:
            v = row(0)
        elif t >= tau[-1]:
            v = row(len(tau) - 1)
        else:
            i = int(np.searchsorted(tau, t, side="right"))        # tau[i-1] <= t < tau[i]
            f = (t - tau[i - 1]) / (tau[i] - tau[i - 1])
            v = (1.0 - f) * row(i - 1) + f * row(i)
        for c, (a, b) in enumerate(COMPONENTS):
            out[k, :, a, b] = v[:, c]
            out[k, :, b, a] = v[:, c]
    return out


def frame_times(case: Case, start_rt: float, n_frames: int) -> np.ndarray:
    """Proper times uniformly spaced in azimuth from R = start_rt r_t to the disruption."""
    orb, disr = case.orbit, case.disruption
    i_tde = disr.index
    far = np.nonzero(orb.R[:i_tde] >= start_rt * case.units.tidal_radius_bh)[0]
    i0 = int(far[-1]) if far.size else 0
    phi = orb.Phi[i0:i_tde + 1]
    sign = np.sign(phi[-1] - phi[0]) or 1.0
    if np.all(np.diff(sign * phi) > 0):
        targets = np.linspace(np.interp(orb.tau[i0], orb.tau, orb.Phi), disr.Phi, n_frames)
        taus = np.interp(sign * targets, sign * phi, orb.tau[i0:i_tde + 1])
    else:                                                    # azimuth not monotonic: use tau
        taus = np.linspace(orb.tau[i0], disr.tau, n_frames)
    taus[-1] = disr.tau
    return taus


# ----------------------------------------------------------------------
# star frame -> black hole coordinates
# ----------------------------------------------------------------------
def coordinate_time(orb) -> np.ndarray:
    return orb.coord_t if orb.coord_t is not None else orb.tau


def to_black_hole(case: Case, tau: float, X: np.ndarray) -> tuple[np.ndarray, ...]:
    r"""Boyer--Lindquist :math:`(t, r, \phi)` of elements at star-frame offsets ``X``.

    ``X`` has shape (3, n), in :math:`R_\star`, in the frame where pertde's tidal
    field and displacements live. Kerr: first-order offsets through the tetrad,
    :math:`\delta x^\mu=\lambda^\mu{}_i\mathsf R(\psi)^i{}_jX^j`, the same change of
    basis as ``kerr.debris_constants``. Newtonian: plain Cartesian addition.
    """
    orb, units = case.orbit, case.units
    r_c = float(np.interp(tau, orb.tau, orb.R))
    phi_c = float(np.interp(tau, orb.tau, orb.Phi))
    t_c = float(np.interp(tau, orb.tau, coordinate_time(orb)))
    x = np.asarray(X, dtype=float) * units.R_star_bh
    if orb.kind == "kerr":
        psi = float(np.interp(tau, orb.tau, orb.Psi))
        Lz = kerr.angular_momentum(orb.Rp, orb.spin)
        tdot, rdot, phidot = kerr.four_velocity_at(orb, r_c, tau)
        legs = kerr_geometry.tetrad(r_c, orb.spin, Lz, tdot, rdot, phidot,
                                    carter=orb.carter, energy=orb.energy)[:, 1:]
        c, s = np.cos(psi), np.sin(psi)
        aux = np.stack([c * x[0] + s * x[1], -s * x[0] + c * x[1], x[2]])
        d = legs @ aux                                          # (4, n): t, r, theta, phi
        return t_c + d[0], r_c + d[1], phi_c + d[3]
    px = r_c * np.cos(phi_c) + x[0]
    py = r_c * np.sin(phi_c) + x[1]
    phi = phi_c + np.angle(np.exp(1j * (np.arctan2(py, px) - phi_c)))
    return np.full(x.shape[1], t_c), np.hypot(px, py), phi


# ----------------------------------------------------------------------
# stage two: constants and free-particle orbits
# ----------------------------------------------------------------------
def radial_terms(kind: str, a: float, r, E, L):
    r""":math:`R(r)`, :math:`R'(r)`, :math:`dt/d\lambda`, :math:`d\phi/d\lambda` (see the module docstring)."""
    if kind == "kerr":
        P = E * (r * r + a * a) - a * L
        D = r * r - 2.0 * r + a * a
        K = r * r + (L - a * E) ** 2
        R = P * P - D * K
        dR = 4.0 * E * r * P - (2.0 * r - 2.0) * K - 2.0 * r * D
        return R, dR, (r * r + a * a) * P / D - a * (a * E - L), a * P / D - (a * E - L)
    R = 2.0 * E * r**4 + 2.0 * r**3 - L * L * r * r
    dR = 8.0 * E * r**3 + 6.0 * r * r - 2.0 * L * L * r
    return R, dR, r * r, L * np.ones_like(r)


def initial_state(case: Case, X: np.ndarray) -> dict:
    """Coordinates, constants and Mino-time radial velocity of every element at the disruption."""
    orb, disr, units = case.orbit, case.disruption, case.units
    t, r, phi = to_black_hole(case, disr.tau, X)
    sign = 1.0 if disr.tau >= 0.0 else -1.0                      # outbound after pericentre
    if orb.kind == "kerr":
        dE, dLz, dQ = kerr.debris_constants(orb, disr, units, X)
        E = orb.energy + dE
        L = kerr.angular_momentum(orb.Rp, orb.spin) + dLz
        epsilon = E - 1.0
        R = radial_terms("kerr", orb.spin, r, E, L)[0]
    else:
        Rdot = float(np.interp(disr.tau, orb.tau, orb.Rdot))
        phidot = float(np.interp(disr.tau, orb.tau, orb.phidot))
        vx = Rdot * np.cos(disr.Phi) - disr.R * phidot * np.sin(disr.Phi)
        vy = Rdot * np.sin(disr.Phi) + disr.R * phidot * np.cos(disr.Phi)
        px, py = r * np.cos(phi), r * np.sin(phi)
        epsilon = 0.5 * (vx**2 + vy**2) - 1.0 / r                 # equals pertde's delta epsilon
        E, L = epsilon, px * vy - py * vx
        R = radial_terms("newtonian", 0.0, r, E, L)[0]
        sign = np.sign(px * vx + py * vy)
        dE, dLz, dQ = epsilon, np.zeros_like(r), np.zeros_like(r)
    u = sign * np.sqrt(np.maximum(R, 0.0))
    return {"t": t, "r": r, "phi": phi, "u": u, "E": E, "L": L, "epsilon": epsilon,
            "dE": dE, "dLz": dLz, "dQ": dQ, "started_at_turning_point": float(np.mean(R < 0))}


def free_orbits(init: dict, kind: str, a: float, frame_t: np.ndarray, r_capture: float,
                eta: float = 0.02, r_escape: float = 1e5) -> dict:
    """Integrate every element and record its (x, y) at the coordinate times ``frame_t``.

    Returns positions (n_frames, n, 2) as float32 (nan once captured or beyond
    ``r_escape``), the coordinate time of each element's first return to
    pericentre (nan if none before the last frame), and a captured flag.
    """
    r, u, phi, t = (np.array(init[k], dtype=float) for k in ("r", "u", "phi", "t"))
    E = np.broadcast_to(init["E"], r.shape).astype(float)
    L = np.broadcast_to(init["L"], r.shape).astype(float)
    n, nf = len(r), len(frame_t)
    pos = np.full((nf, n, 2), np.nan, dtype=np.float32)
    nxt = np.searchsorted(frame_t, t, side="right")             # frames already passed at start
    for k in range(int(nxt.max())):
        early = nxt > k
        pos[k, early] = np.stack([r[early] * np.cos(phi[early]),
                                  r[early] * np.sin(phi[early])], axis=1)
    returned = np.full(n, np.nan)
    captured = np.zeros(n, dtype=bool)
    active = nxt < nf

    def deriv(rr, uu, EE, LL):
        _, dR, tdot, pdot = radial_terms(kind, a, rr, EE, LL)
        return uu, 0.5 * dR, pdot, tdot

    while active.any():
        i = np.nonzero(active)[0]
        r0, u0, p0, t0, Ei, Li = r[i], u[i], phi[i], t[i], E[i], L[i]
        h = eta / np.sqrt(r0)
        k1 = deriv(r0, u0, Ei, Li)
        k2 = deriv(r0 + 0.5 * h * k1[0], u0 + 0.5 * h * k1[1], Ei, Li)
        k3 = deriv(r0 + 0.5 * h * k2[0], u0 + 0.5 * h * k2[1], Ei, Li)
        k4 = deriv(r0 + h * k3[0], u0 + h * k3[1], Ei, Li)
        r1, u1, p1, t1 = (y + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
                          for y, a1, a2, a3, a4 in zip((r0, u0, p0, t0), k1, k2, k3, k4))

        first = (u0 < 0) & (u1 >= 0) & np.isnan(returned[i])    # pericentre passage
        returned[i[first]] = t0[first] + (t1 - t0)[first] * (-u0[first]) / (u1 - u0)[first]

        while True:                                              # record crossed frames
            pending = nxt[i] < nf
            due = pending.copy()
            due[pending] = t1[pending] >= frame_t[nxt[i][pending]]
            if not due.any():
                break
            j = i[due]
            f = (frame_t[nxt[j]] - t0[due]) / (t1[due] - t0[due])
            rr = r0[due] + f * (r1[due] - r0[due])
            pp = p0[due] + f * (p1[due] - p0[due])
            pos[nxt[j], j, 0] = rr * np.cos(pp)
            pos[nxt[j], j, 1] = rr * np.sin(pp)
            nxt[j] += 1

        r[i], u[i], phi[i], t[i] = r1, u1, p1, t1
        lost = (r1 < r_capture) | (r1 > r_escape) | ~np.isfinite(r1)
        captured[i[r1 < r_capture]] = True
        active[i[(nxt[i] >= nf) | lost]] = False
    return {"positions": pos, "returned": returned, "captured": captured}


# ----------------------------------------------------------------------
# stage two: the fallback rate (paper's weighted estimator)
# ----------------------------------------------------------------------
class Cells:
    r"""Mass-weighted cells: radial cells of the stellar grid times a set of directions.

    The displacement of :func:`pertde.debris.displacement_field` is linear in the
    collapsed tensors :math:`X^{jk}(r)=\sum_n q_n^{jk}\xi^{(n)}(r)`, whose four
    independent components (``COMPONENTS``) multiply fixed angular factors.
    """

    def __init__(self, star: Star, n_hat: np.ndarray, d_omega: np.ndarray):
        x = star.x
        self.r = 0.5 * (x[1:] + x[:-1])
        self.shell = self.r**2 * np.diff(x) * 0.5 * (star.rho[1:] + star.rho[:-1])
        self.d_omega = d_omega
        self.n = n_hat
        sin_t = np.sqrt(np.maximum(1.0 - n_hat[2]**2, 1e-300))
        self.dth = np.vstack((n_hat[0] * n_hat[2] / sin_t, n_hat[1] * n_hat[2] / sin_t, -sin_t))
        self.dph = np.vstack((-n_hat[1], n_hat[0], np.zeros_like(n_hat[0])))
        self.inv_sin2 = 1.0 / sin_t**2

        def contract(u, v):                       # u^j v^k e_c^{jk} for each component c
            return np.stack([u[0] * v[0], u[1] * v[1], u[2] * v[2], u[0] * v[1] + u[1] * v[0]])

        self.S, self.Tt, self.Tp = contract(self.n, self.n), contract(self.n, self.dth), \
            contract(self.n, self.dph)
        self.xi_r = np.array([np.interp(self.r, x, f) for f in star.xi_r])
        self.xi_h = np.array([np.interp(self.r, x, f) for f in star.xi_h])

    def positions(self, q: np.ndarray, cells: slice) -> list[np.ndarray]:
        """Displaced positions ``r n + xi`` (three components, each (n_r, n_dir))."""
        qc = np.stack([q[:, a, b] for a, b in COMPONENTS], axis=1)
        Xr = self.xi_r[:, cells].T @ qc
        Xh = self.xi_h[:, cells].T @ qc
        radial = self.r[cells][:, None] + Xr @ self.S
        theta = 2.0 * (Xh @ self.Tt)
        phi = 2.0 * (Xh @ self.Tp) * self.inv_sin2
        return [self.n[i] * radial + self.dth[i] * theta + self.dph[i] * phi for i in range(3)]

    def mass(self, cells: slice) -> np.ndarray:
        return self.shell[cells][:, None] * self.d_omega[None, :]


_WORK: dict = {}                # read-only data shared with forked workers


def random_directions(n_omega: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic random directions and their solid angles, as in ``whole_star_sample``."""
    vec = np.random.default_rng(seed).normal(size=(3, n_omega))
    return vec / np.linalg.norm(vec, axis=0), np.full(n_omega, 4.0 * np.pi / n_omega)


def fallback_kwargs(orb) -> dict:
    """Keyword arguments of ``backend.fallback_time``, exactly as ``compute_debris`` passes them."""
    kw = dict(spin=orb.spin, energy=orb.energy)
    if orb.kind == "kerr":
        kw["Lz"] = kerr.angular_momentum(orb.Rp, orb.spin)
    return kw


def _debris_chunk(directions: slice):
    w = _WORK
    cells, case = w["random_cells"], w["case"]
    sub = Cells.__new__(Cells)
    sub.__dict__.update(cells.__dict__)
    for name in ("n", "dth", "dph", "S", "Tt", "Tp"):
        setattr(sub, name, getattr(cells, name)[:, directions])
    sub.inv_sin2, sub.d_omega = cells.inv_sin2[directions], cells.d_omega[directions]
    pos = np.array([c.ravel() for c in sub.positions(w["q_tde"], slice(None))])
    mass = sub.mass(slice(None)).ravel()
    orb = case.orbit
    dE, dLz, dQ = case.backend.debris_constants(orb, case.disruption, case.units, pos)
    T, fate = case.backend.fallback_time(dE, dLz, dQ, **fallback_kwargs(orb))
    bound = fate == int(Fate.BOUND)
    counts, _ = np.histogram(T[bound] / w["delta_T"], bins=w["T_edges"], weights=mass[bound])
    fractions = np.array([mass[fate == int(f)].sum() for f in Fate])
    return counts, fractions, mass.sum()


def fallback_rate(case: Case, n_omega: int, pool, chunk: int = 128) -> dict:
    """Weighted-estimator fallback rate, normalised as in the paper (400 log bins on [1, 1e6])."""
    d_eps = delta_epsilon(case.units, case.orbit.Rp)
    edges = _WORK["T_edges"]
    parts = [slice(i, min(i + chunk, n_omega)) for i in range(0, n_omega, chunk)]
    results = pool.map(_debris_chunk, parts)
    counts = sum(r[0] for r in results)
    fractions = sum(r[1] for r in results)
    total = sum(r[2] for r in results)
    return {"T_over_dT": np.sqrt(edges[1:] * edges[:-1]),
            "rate": counts / total / np.diff(edges),          # (dM/dT)/(M_star/Delta T)
            "fractions": {f.name.lower(): float(fractions[f] / total) for f in Fate},
            "delta_E": d_eps, "delta_T": d_eps**-1.5,
            "delta_T_days": float(case.units.time_bh_to_days(d_eps**-1.5))}


# ----------------------------------------------------------------------
# views
# ----------------------------------------------------------------------
def views(positions: np.ndarray, bound: np.ndarray, n_fixed: int, w_orbit: float,
          w_star: float) -> dict:
    """Half-width of the black-hole-centred view, and centre/half-width of the star close-up.

    The main view is centred on the black hole. For the first ``n_fixed`` frames
    (up to the disruption) its half-width is ``w_orbit``; afterwards it grows so
    that 99 % of the bound debris stays inside, never shrinking. The close-up is
    centred on the elements' centre of mass with half-width ``w_star`` or the
    99th-percentile spread about it, whichever is larger, and is shown until the
    debris is wider than a tenth of the main view (it is then visible there).
    """
    n = len(positions)
    main = np.full(n, w_orbit)
    close = np.empty((n, 3))
    for k, p in enumerate(positions):
        alive = p[np.isfinite(p[:, 0])]
        cm = alive.mean(axis=0)
        close[k] = (*cm, max(w_star, 1.3 * np.percentile(np.hypot(*(alive - cm).T), 99.0)))
        if k >= n_fixed:
            q = p[bound]
            q = q[np.isfinite(q[:, 0])]
            main[k] = max(w_orbit, 1.15 * np.percentile(np.hypot(*q.T), 99.0))
    main = np.maximum.accumulate(main)                              # never zoom back in
    close[:, 2] = np.maximum.accumulate(close[:, 2])
    log_main = np.log(main[n_fixed:])
    padded = np.concatenate([np.full(4, log_main[0]), log_main, np.full(4, log_main[-1])])
    main[n_fixed:] = np.exp(np.convolve(padded, np.ones(9) / 9.0, mode="valid"))
    visible = close[:, 2] < 0.1 * main
    last = np.maximum.accumulate(np.where(visible, np.arange(n), 0))
    close = close[last]                     # once hidden, the close-up keeps its last view
    return {"main": main, "close": close, "close_visible": visible}


# ----------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------
class Frame:
    """One persistent figure whose artists are updated frame by frame."""

    def __init__(self, d: dict):
        self.d = d
        orb = d["case"].orbit
        ox, oy = orb.R * np.cos(orb.Phi), orb.R * np.sin(orb.Phi)
        style = dict(c=d["epsilon"], cmap="RdBu_r", vmin=-d["eps_max"], vmax=d["eps_max"],
                     alpha=0.7, linewidths=0)
        with plt.rc_context(STYLE):
            self.fig = fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
            fig.patch.set_facecolor("white")

            # the black hole's rest frame, centred on the black hole
            ax = self.ax = fig.add_axes([0.075, 0.09, 0.475, 0.87])
            ax.set_facecolor("#05060f")
            ax.plot(ox, oy, ls=":", color="0.55", lw=1.0)
            self.points = ax.scatter(*d["positions"][0].T, s=0.8, **style)
            ax.add_patch(Circle((0, 0), max(d["r_horizon"], 1e-9), color="k", zorder=4))
            ax.plot([0], [0], "o", ms=7, mfc="k", mec="0.7", mew=1.0, zorder=5)
            self.marker, = ax.plot([], [], "s", ms=12, mfc="none", mec="w", mew=1.0, zorder=6)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$x\ (GM/c^2)$")
            ax.set_ylabel(r"$y\ (GM/c^2)$")
            cax = fig.add_axes([0.565, 0.09, 0.011, 0.87])
            cb = fig.colorbar(self.points, cax=cax)
            cb.set_label(r"$\varepsilon/\Delta E$ after disruption")
            cb.solids.set_alpha(1.0)

            # magnified close-up of the star, in the same x-y axes
            ac = self.ax_close = fig.add_axes([0.668, 0.43, 0.178, 0.52])
            ac.set_facecolor("#05060f")
            ac.plot(ox, oy, ls=":", color="0.55", lw=1.0)
            self.close_points = ac.scatter(*d["positions"][0].T, s=1.2, **style)
            ac.set_aspect("equal")
            ac.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ac.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ac.tick_params(labelsize=13)
            ac.text(0.5, 1.02, "star close-up (white square)", transform=ac.transAxes,
                    ha="center", va="bottom", fontsize=14)
            self.close_note = ac.text(0.5, 0.5, "debris now resolved\nin the main view",
                                      transform=ac.transAxes, ha="center", va="center",
                                      color="0.85", fontsize=14, visible=False)

            # text
            fig.text(0.865, 0.95, d["case_text"], ha="left", va="top", fontsize=15, linespacing=1.45)
            self.clock = fig.text(0.865, 0.64, "", ha="left", va="top", fontsize=15, linespacing=1.45)
            self.stage = fig.text(0.865, 0.52, "", ha="left", va="top", fontsize=14,
                                  color="C3", linespacing=1.35)

            # fallback rate
            af = self.ax_fall = fig.add_axes([0.675, 0.09, 0.30, 0.24])
            af.set_xscale("log")
            af.set_yscale("log")
            fb = d["fallback"]
            show = fb["rate"] > 0
            af.plot(fb["T_over_dT"][show], fb["rate"][show], color="C3")
            af.plot(*d["guide"], color="k", ls="--", lw=1.3)
            af.text(0.97, 0.92, r"$T^{-5/3}$", transform=af.transAxes, ha="right", va="top",
                    fontsize=14)
            af.set_xlim(*d["fall_xlim"])
            af.set_ylim(*d["fall_ylim"])
            self.cursor = af.axvline(d["fall_xlim"][0], color="0.4", lw=1.4)
            af.set_xlabel(r"$T/\Delta T$")
            af.set_ylabel(r"$(\mathrm{d}M/\mathrm{d}T)/(M_\star/\Delta T)$", fontsize=14)

    def draw(self, k: int) -> None:
        d = self.d
        units = d["case"].units
        p = d["positions"][k]
        self.points.set_offsets(p)
        w = d["views"]["main"][k]
        self.ax.set_xlim(-w, w)
        self.ax.set_ylim(-w, w)

        cx, cy, wc = d["views"]["close"][k]
        shown = bool(d["views"]["close_visible"][k])
        self.close_points.set_offsets(p if shown else np.empty((0, 2)))
        self.close_note.set_visible(not shown)
        self.marker.set_data([cx] if shown else [], [cy] if shown else [])
        self.ax_close.set_xlim(cx - wc, cx + wc)
        self.ax_close.set_ylim(cy - wc, cy + wc)
        self.ax_close.tick_params(labelbottom=shown, labelleft=shown)

        dt = d["times"][k] - d["t_tde"]
        hours = dt * units.t_bh_s / 3600.0
        when = rf"{hours:+.2f} h" if abs(hours) < 48 else rf"{hours / 24:+.1f} d"
        if abs(dt) < 1e4:
            in_m = rf"{dt:+.0f}"
        else:
            e = int(np.floor(np.log10(abs(dt))))
            in_m = rf"{dt / 10**e:+.2f}\times10^{{{e}}}"
        self.clock.set_text(rf"$t - t_{{\rm TDE}}$ = {when}" + "\n"
                            + rf"$\quad = {in_m}\,M$")
        if k < d["n_pre"]:
            self.stage.set_text("tidal deformation\n(linear $\\ell=2$ modes)\n"
                                + rf"$E_Q/\gamma|U_{{\rm bind}}| = {d['progress'][k]:.2f}$")
        elif k < d["n_pre"] + d["n_hold"]:
            self.stage.set_text("disrupted:\n" + rf"$E_Q = \gamma|U_{{\rm bind}}|$" + "\n"
                                + rf"at $R = {d['case'].disruption.R:.1f}\ GM/c^2$")
        else:
            fr = d["fractions"]
            self.stage.set_text("free-particle orbits\n"
                                + f"bound {100 * fr['bound']:.0f}%\nunbound {100 * fr['unbound']:.0f}%"
                                + (f"\ncaptured {100 * fr['captured']:.0f}%" if fr["captured"] > 0 else ""))
        lo, hi = d["fall_xlim"]
        x = dt / d["fallback"]["delta_T"]
        self.cursor.set_xdata([min(max(x, lo), hi)] * 2)
        self.cursor.set_visible(x > lo)


def _draw_block(job: tuple[list[int], str]) -> int:
    """Draw the frames ``ks`` to numbered PNGs in ``folder``; one figure per worker."""
    ks, folder = job
    frame = Frame(_WORK["draw"])
    for j, k in ks:
        frame.draw(k)
        frame.fig.savefig(os.path.join(folder, f"frame_{j:05d}.png"), dpi=DPI)
    plt.close(frame.fig)
    return len(ks)


def encoder(ffmpeg: str) -> list[str]:
    """The first of :data:`ENCODERS` this ffmpeg can actually open."""
    for name, options in ENCODERS:
        probe = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                 "color=size=64x64:duration=0.1", "-c:v", name, "-f", "null", "-"]
        if subprocess.run(probe, capture_output=True).returncode == 0:
            return ["-c:v", name, *options]
    raise RuntimeError(f"{ffmpeg} cannot encode with any of {[n for n, _ in ENCODERS]}")


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--star", default="MAMS1Msun")
    ap.add_argument("--mbh", type=float, default=1e6, help="black hole mass in Msun")
    ap.add_argument("--backend", choices=("kerr", "newtonian"), default="kerr")
    ap.add_argument("--Rp", type=float, default=20.0, help="pericentre in GM/c^2")
    ap.add_argument("--spin", type=float, default=0.2, help="Kerr spin; negative = retrograde")
    ap.add_argument("--N", type=int, default=5000, help="orbit samples (the paper used 5000)")
    ap.add_argument("--particles", type=int, default=30000, help="equal-mass fluid elements shown")
    ap.add_argument("--start", type=float, default=3.0, help="first frame at R = START tidal radii")
    ap.add_argument("--days", type=float, default=20.0, help="time shown after the disruption")
    ap.add_argument("--n-omega", type=int, default=16384, help="directions for the fallback rate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, nargs=3, default=(9.0, 0.8, 21.0),
                    metavar=("APPROACH", "HOLD", "DEBRIS"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pertde-dir", type=Path,
                    default=Path(os.environ.get("PERTDE_DIR", "~/PerTDE_relatistic")).expanduser())
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "tde_movie")
    ap.add_argument("--preview", action="store_true", help="write five stills, no movie")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = ap.parse_args(argv)
    if args.backend == "newtonian":
        args.spin = 0.0
    if not abs(args.spin) < 1.0 or args.Rp <= 0 or args.N < 100 or args.days <= 0:
        ap.error("need |spin| < 1, Rp > 0, N >= 100 and days > 0")
    t_start = time.time()

    # stage one, and the elements' deformation up to the disruption
    case = solve_case(args.star, args.pertde_dir, args.mbh, args.backend, args.Rp, args.spin, args.N)
    orb, disr, units = case.orbit, case.disruption, case.units
    n_pre, n_hold, n_post = (max(2, int(round(s * args.fps))) for s in args.seconds)
    taus = frame_times(case, args.start, n_pre)
    q_frames = amplitudes_at(case.star, units, case.field, taus)
    r_lag, n_hat, _ = sample_star(case.star, q_frames[-1], n_particles=args.particles, seed=args.seed)
    pre = np.empty((n_pre, args.particles, 2), dtype=np.float32)
    pre_t = np.empty(n_pre)
    X = None
    for k, tau in enumerate(taus):
        X = r_lag * n_hat + displacement_field(case.star, q_frames[k], r_lag, n_hat)
        _, r_k, p_k = to_black_hole(case, tau, X)
        pre[k] = np.stack([r_k * np.cos(p_k), r_k * np.sin(p_k)], axis=1)
        pre_t[k] = float(np.interp(tau, orb.tau, coordinate_time(orb)))
    progress = np.interp(taus, orb.tau, case.E_Q) / disr.threshold

    # stage two: the elements' free orbits (X is the configuration at the disruption)
    init = initial_state(case, X)
    t_tde = float(np.interp(disr.tau, orb.tau, coordinate_time(orb)))
    span = args.days * 86400.0 / units.t_bh_s
    post_t = t_tde + np.geomspace(20.0, span, n_post)
    r_h = kerr.horizon(orb.spin) if orb.kind == "kerr" else 0.0
    orbits = free_orbits(init, orb.kind, orb.spin, post_t, r_capture=max(1.02 * r_h, 1e-6))
    bound = init["epsilon"] < 0.0
    T_pertde, _ = case.backend.fallback_time(init["dE"], init["dLz"], init["dQ"], **fallback_kwargs(orb))
    back = bound & np.isfinite(orbits["returned"]) & np.isfinite(T_pertde)
    rel = np.abs((orbits["returned"][back] - init["t"][back]) - T_pertde[back]) / T_pertde[back]

    positions = np.concatenate([pre, np.repeat(pre[-1:], n_hold, axis=0), orbits["positions"]])
    times = np.concatenate([pre_t, np.full(n_hold, t_tde), post_t])
    if args.preview:
        picks = sorted({int(round(f * (len(times) - 1))) for f in (0.0, 0.28, 0.36, 0.7, 1.0)})
    else:
        picks = list(range(len(times)))

    # the fallback rate
    ctx = get_context("fork")
    d_eps = delta_epsilon(units, orb.Rp)
    _WORK.update(random_cells=Cells(case.star, *random_directions(args.n_omega, args.seed)),
                 q_tde=q_frames[-1], delta_T=d_eps**-1.5, T_edges=np.logspace(0.0, 6.0, 401),
                 case=case)
    with ctx.Pool(args.workers) as pool:
        fallback = fallback_rate(case, args.n_omega, pool)
    xf, rate = fallback["T_over_dT"], fallback["rate"]
    peak = int(np.argmax(rate))
    fallback["peak_days"] = float(xf[peak] * fallback["delta_T_days"])
    visible = rate >= rate.max() / 1e3
    lo, hi = xf[visible][0] / 1.5, xf[visible][-1] * 1.5
    late = np.nonzero(visible & (xf > 4 * xf[peak]))[0]
    anchor = late[0] if late.size else peak
    gx = np.array([lo, hi])
    guide = (gx, 3.0 * rate[anchor] * (gx / xf[anchor]) ** (-5.0 / 3.0))

    eps = init["epsilon"] / d_eps
    beta = units.tidal_radius_bh / orb.Rp
    spin_text = rf"$a = {orb.spin:g}$" if orb.kind == "kerr" else "Newtonian"
    view = views(positions, bound, n_pre + n_hold, w_orbit=1.1 * args.start * units.tidal_radius_bh,
                 w_star=2.6 * units.R_star_bh)
    captured = orbits["captured"]
    _WORK["draw"] = dict(
        case=case, positions=positions, times=times, t_tde=t_tde, views=view,
        epsilon=eps, eps_max=float(np.percentile(np.abs(eps), 99.0)),
        n_pre=n_pre, n_hold=n_hold, progress=progress, r_horizon=r_h,
        fallback=fallback, guide=guide, fall_xlim=(lo, hi),
        fall_ylim=(rate.max() / 1e3, rate.max() * 4.0),
        fractions={"bound": float((bound & ~captured).mean()), "unbound": float((~bound).mean()),
                   "captured": float(captured.mean())},
        case_text=(rf"$M_\star = {units.M_star_msun:.3g}\,M_\odot$" + "\n"
                   + rf"$M = 10^{{{np.log10(args.mbh):.3g}}}\,M_\odot$" + "\n" + spin_text + "\n"
                   + rf"$R_p = {orb.Rp:g}\ GM/c^2$" + "\n" + rf"$\beta = {beta:.2f}$"))

    args.out.mkdir(parents=True, exist_ok=True)
    spin_tag = f"a{orb.spin:g}".replace("-", "m")
    stem = args.out / (f"{args.star}_{orb.kind}_{spin_tag}_Rp{orb.Rp:g}".replace(".", "p"))
    record = {
        "star": args.star, "M_bh_msun": args.mbh, "backend": orb.kind, "spin": orb.spin,
        "Rp": orb.Rp, "N": args.N, "gamma": case.gamma, "beta": beta,
        "tidal_radius": units.tidal_radius_bh, "R_star_bh": units.R_star_bh,
        "R_tde": disr.R, "tau_tde": disr.tau, "t_tde": t_tde, "threshold": disr.threshold,
        "particles": args.particles, "seed": args.seed, "days_after_disruption": args.days,
        "bound_fraction_particles": float(bound.mean()),
        "captured_fraction_particles": float(captured.mean()),
        "started_at_turning_point_fraction": init["started_at_turning_point"],
        "return_time_check": {
            "returned_bound_elements": int(back.sum()),
            "median_relative_difference_vs_pertde_fallback_time": float(np.median(rel)) if rel.size else None,
            "p99_relative_difference": float(np.percentile(rel, 99)) if rel.size else None,
            "note": "first return to pericentre after the disruption vs pertde's radial period; "
                    "the integration drops delta Q and starts each element slightly after its own pericentre"},
        "fallback": {k: v for k, v in fallback.items() if k not in ("T_over_dT", "rate")},
        "frames": {"approach": n_pre, "hold": n_hold, "debris": n_post, "fps": args.fps,
                   "start_tidal_radii": args.start},
        "view_half_width_range": [float(view["main"].min()), float(view["main"].max())],
        "n_omega": args.n_omega,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                     "pertde": pertde.__version__},
    }

    if args.preview:
        frame = Frame(_WORK["draw"])
        for j, k in enumerate(picks):
            frame.draw(k)
            frame.fig.savefig(f"{stem}-preview-{j}.png", dpi=DPI)
        print(json.dumps(record, indent=1))
        return 0

    if not args.ffmpeg:
        raise SystemExit("ffmpeg not found on PATH; pass --ffmpeg /path/to/ffmpeg")
    codec = encoder(args.ffmpeg)
    with tempfile.TemporaryDirectory(prefix="tde_movie_") as folder:
        # frames are written as numbered PNGs by the workers, then encoded in one pass
        numbered = list(enumerate(picks))
        step = -(-len(numbered) // args.workers)
        jobs = [(numbered[i:i + step], folder) for i in range(0, len(numbered), step)]
        with ctx.Pool(args.workers) as pool:
            drawn = sum(pool.map(_draw_block, jobs))
        if drawn != len(picks):
            raise RuntimeError(f"drew {drawn} of {len(picks)} frames")
        command = [args.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                   "-framerate", str(args.fps), "-i", os.path.join(folder, "frame_%05d.png"),
                   "-an", *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{stem}.mp4"]
        if subprocess.run(command).returncode != 0:
            raise RuntimeError("ffmpeg encoding failed")
    record.update(encoder=codec[1], seconds=len(picks) / args.fps,
                  runtime_s=round(time.time() - t_start, 1))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {stem}.mp4 ({len(picks)} frames, {codec[1]}) in {record['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

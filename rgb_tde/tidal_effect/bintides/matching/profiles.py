r"""Stellar background and canonical mode functions for coefficient matching.

The nonlinear coefficients (THEORY.md II.4) need more of the stellar model than
the linear code does: the pressure, :math:`\Gamma_1`, the Brunt--Vaisala
discriminant and the radial functions of every retained mode. They are read
here directly from GYRE's ``detail.l2.n*.h5`` files, in code units
(:math:`G=M_\odot=R_\odot=1`), for the modes of one :class:`TidalBody` and with
exactly its normalisation and sign convention.

* :class:`Background` -- :math:`r,\rho_0,p_0,\Gamma_1,g,M_r` and GYRE's
  :math:`V=V_2x^2`, :math:`A_s`, :math:`c_1`. The pressure is
  :math:`p_0=GM\rho_0/(Rc_1V_2)`, GYRE's own definition of :math:`V_2` and
  :math:`c_1` rearranged so that nothing divides by :math:`r` at the centre.
  Repeated radii mark density interfaces; :attr:`Background.segments` lists the
  index ranges between them.
* :class:`ModeFunctions` -- the canonical radial functions
  :math:`f_n=\operatorname{sgn}(D_n)\xi_{r,n}/\sqrt{MN_n}` and
  :math:`h_n=\operatorname{sgn}(D_n)\xi_{h,n}/\sqrt{MN_n}` (displacement per unit
  canonical amplitude, multiplying unit-normalised real harmonics), and the
  frequencies in code units.

Everything read is cross-checked against :class:`pertde.star.Star` (the source
of the linear body), and every file read is recorded with its SHA-256.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import h5py
import numpy as np

_BACKGROUND_FIELDS = ("x", "rho", "M_r", "Gamma_1", "As", "V_2", "c_1")
_NATIVE_PERTURBATION_FIELDS = ("eul_Phi", "deul_Phi", "eul_P", "lag_P")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _real(dataset) -> np.ndarray:
    data = dataset[:]
    if data.dtype.names and "re" in data.dtype.names:
        if np.any(data["im"] != 0):
            raise ValueError("complex eigenfunction: adiabatic modes must be real")
        return np.asarray(data["re"], dtype=float)
    return np.asarray(data, dtype=float)


@dataclass(frozen=True, eq=False)
class Background:
    """Equilibrium structure on GYRE's grid, in code units (see the module docstring)."""

    name: str
    mass: float
    radius: float
    x: np.ndarray
    r: np.ndarray
    rho: np.ndarray
    pressure: np.ndarray
    gamma1: np.ndarray
    M_r: np.ndarray
    gravity: np.ndarray
    V: np.ndarray
    As: np.ndarray
    c1: np.ndarray
    sources: dict
    # These are retained solely to verify that an external MESA EOS table is
    # from the same equilibrium model.  ``load_degree_modes`` has no EOS-table
    # use, so its backgrounds intentionally leave them as None.
    mass_cgs: float | None = None
    radius_cgs: float | None = None
    density_unit_cgs: float | None = None

    @property
    def n_points(self) -> int:
        return int(self.r.size)

    @property
    def interfaces(self) -> np.ndarray:
        """Indices ``i`` with ``r[i] == r[i+1]`` (a density interface between them)."""
        return np.flatnonzero(np.diff(self.r) == 0)

    @property
    def segments(self) -> list[slice]:
        """Index ranges of the smooth pieces between interfaces, in order."""
        cuts = [0] + [int(i) + 1 for i in self.interfaces] + [self.n_points]
        return [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]

    def dlnrho_dlnr(self) -> np.ndarray:
        r""":math:`d\ln\rho_0/d\ln r=-V/\Gamma_1-A_s` (GYRE's definition of :math:`A_s`)."""
        return -self.V / self.gamma1 - self.As


@dataclass(frozen=True, eq=False)
class ModeFunctions:
    """Canonical radial functions of a body's retained modes, on the background grid."""

    background: Background
    n_pg: np.ndarray
    omega: np.ndarray
    f: np.ndarray
    h: np.ndarray
    native: "NativePerturbations | None" = None

    @property
    def n_modes(self) -> int:
        return int(self.n_pg.size)


@dataclass(frozen=True, eq=False)
class NativePerturbations:
    r"""Canonical linear perturbations saved by GYRE's detail output.

    These are retained with the displacement functions rather than
    re-integrated from sampled eigenfunctions.  In particular, ``p_lagrange``
    supplies the slopes used by the Hermite radial interpolant.  The separate
    Galerkin Poisson solution remains the source of all self-gravity
    coefficients.
    """

    phi: np.ndarray
    dphi: np.ndarray
    p_euler: np.ndarray
    p_lagrange: np.ndarray


def _star_dir(body) -> str:
    if body.star is None:
        raise ValueError(f"body {body.name!r} has no stellar model; coefficients need "
                         "the GYRE files (build it with TidalBody.from_star)")
    return body.star.source_dir


def _read_detail(path: str) -> dict:
    with h5py.File(path, "r") as f:
        out = {name: np.asarray(f[name][:], dtype=float) for name in _BACKGROUND_FIELDS}
        out["xi_r"] = _real(f["xi_r"])
        out["xi_h"] = _real(f["xi_h"])
        missing = [name for name in _NATIVE_PERTURBATION_FIELDS if name not in f]
        if missing:
            raise ValueError(f"{path}: missing required native GYRE perturbation fields {missing}")
        out.update({name: _real(f[name]) for name in _NATIVE_PERTURBATION_FIELDS})
        out["l"] = int(f.attrs["l"])
        out["n_pg"] = int(f.attrs["n_pg"])
        omega = np.asarray(f.attrs["omega"]).tolist()           # stored as a (re, im) pair
        re, im = (omega if isinstance(omega, (tuple, list)) else (omega, 0.0))
        if im != 0:
            raise ValueError(f"{path}: complex eigenfrequency {omega}")
        out["omega"] = float(re)
    return out


def load_background(body) -> Background:
    """The background of ``body``'s star, from its GYRE detail files (all must agree)."""
    return mode_functions(body).background


def mode_functions(body) -> ModeFunctions:
    r"""Background and canonical :math:`f_n, h_n` for ``body``'s retained modes.

    Raises
    ------
    ValueError
        If a detail file is missing, the files disagree on the background, or
        anything read differs from the :class:`pertde.star.Star` behind ``body``.
    """
    directory = _star_dir(body)
    star = body.star
    if body.n_modes == 0:
        raise ValueError(f"body {body.name!r} retains no modes")
    sources = {}
    summary = os.path.join(directory, "summary.h5")
    sources[os.path.basename(summary)] = _sha256(summary)
    details = []
    for n in body.n_pg:
        path = os.path.join(directory, f"detail.l2.n{int(n):+d}.h5")
        if not os.path.isfile(path):
            raise ValueError(f"missing GYRE detail file {path}")
        details.append(_read_detail(path))
        sources[os.path.basename(path)] = _sha256(path)

    first = details[0]
    for d in details[1:]:
        for name in _BACKGROUND_FIELDS:
            if not np.array_equal(d[name], first[name]):
                raise ValueError(f"detail files of {body.name!r} disagree on {name!r}")

    # cross-check against the pertde model behind the body
    idx = np.searchsorted(star.n_pg, body.n_pg) if np.all(np.diff(star.n_pg) > 0) else \
        np.array([int(np.flatnonzero(star.n_pg == n)[0]) for n in body.n_pg])
    if not np.array_equal(first["x"], star.x):
        raise ValueError("GYRE grid differs from the pertde model's")
    if not np.allclose(first["rho"] * star.R_star_cm**3 / star.M_star_g, star.rho, rtol=1e-14, atol=0):
        raise ValueError("GYRE density differs from the pertde model's")
    for k, d in enumerate(details):
        if d["l"] != 2:
            raise ValueError(f"detail file for n_pg={int(body.n_pg[k])} has l={d['l']}, expected l=2")
        if d["n_pg"] != int(body.n_pg[k]):
            raise ValueError(f"detail file for n_pg={int(body.n_pg[k])} reports {d['n_pg']}")
        detail_omega = d["omega"] * np.sqrt(body.mass / body.radius**3)
        if not np.isclose(detail_omega, body.omega[k], rtol=1e-12, atol=0):
            raise ValueError(f"detail file for n_pg={d['n_pg']} has omega={detail_omega:.16g}, "
                             f"but the summary/body has {body.omega[k]:.16g}")
        if not (np.array_equal(d["xi_r"], star.xi_r[idx[k]]) and np.array_equal(d["xi_h"], star.xi_h[idx[k]])):
            raise ValueError(f"eigenfunction n_pg={d['n_pg']} differs from the pertde model's")

    units = body.units
    if units is None:
        raise ValueError("body has no code units")
    c = units.constants
    M, R = float(body.mass), float(body.radius)
    x = first["x"]
    rho = first["rho"] / (c.msun_g / c.rsun_cm**3)
    M_r = first["M_r"] / c.msun_g
    r = R * x
    V = first["V_2"] * x**2
    with np.errstate(divide="ignore", invalid="ignore"):
        gravity = np.where(r > 0, M_r / r**2, 0.0)            # g -> 0 at the centre
    pressure = M * rho / (R * first["c_1"] * first["V_2"])
    background = Background(name=body.name, mass=M, radius=R, x=x, r=r, rho=rho,
                            pressure=pressure, gamma1=first["Gamma_1"], M_r=M_r,
                            gravity=gravity, V=V, As=first["As"], c1=first["c_1"],
                            sources=sources, mass_cgs=M * c.msun_g, radius_cgs=R * c.rsun_cm,
                            density_unit_cgs=c.msun_g / c.rsun_cm**3)
    for arr in (background.x, background.r, background.rho, background.pressure, background.gamma1,
                background.M_r, background.gravity, background.V, background.As, background.c1):
        arr.flags.writeable = False

    scale = body.sign[:, None] / np.sqrt(M * body.norm[:, None])
    f = np.array([d["xi_r"] for d in details]) * scale
    h = np.array([d["xi_h"] for d in details]) * scale
    native = NativePerturbations(
        phi=np.array([d["eul_Phi"] for d in details]) * (M / R**2) * scale,
        dphi=np.array([d["deul_Phi"] for d in details]) * (M / R**3) * scale,
        p_euler=np.array([d["eul_P"] for d in details]) * pressure * scale / R,
        p_lagrange=np.array([d["lag_P"] for d in details]) * pressure * scale / R)
    for arr in (f, h, *vars(native).values()):
        arr.flags.writeable = False
    modes = ModeFunctions(background=background, n_pg=np.array(body.n_pg), omega=np.array(body.omega),
                          f=f, h=h, native=native)
    _check_native_perturbations(modes)
    return modes


# ----------------------------------------------------------------------
# derivatives from the oscillation equations (THEORY.md II.5)
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ModeDerivatives:
    r"""Radial derivatives and perturbations of each mode, from the oscillation equations.

    All arrays are ``(n_modes, n_points)`` on the background grid, per unit
    canonical amplitude and multiplying the unit-normalised harmonic:
    :math:`\Phi'`, :math:`d\Phi'/dr`, :math:`p'`, :math:`\delta p`,
    :math:`d=\nabla\cdot\boldsymbol\xi`, :math:`f'` and :math:`h'`; plus the
    finite-difference :math:`f'` and :math:`h'` (``df_fd``, ``dh_fd``), which are
    kept only to diagnose the eigenfunction accuracy.
    """

    phi: np.ndarray
    dphi: np.ndarray
    p_euler: np.ndarray
    p_lagrange: np.ndarray
    divergence: np.ndarray
    df: np.ndarray
    dh: np.ndarray
    df_fd: np.ndarray
    dh_fd: np.ndarray


def _cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Running trapezoid integral along the last axis, starting at 0 (repeated x add nothing)."""
    out = np.zeros_like(y)
    out[..., 1:] = np.cumsum(0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1)
    return out


def _over_r(y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """y / r, with the centre value continued linearly from the first two interior points."""
    out = np.empty_like(y)
    out[..., 1:] = y[..., 1:] / r[1:]
    if r[0] == 0:
        out[..., 0] = 2 * out[..., 1] - out[..., 2] if r.size > 2 else out[..., 1]
    else:
        out[..., 0] = y[..., 0] / r[0]
    return out


def _relative_identity_error(a: np.ndarray, b: np.ndarray) -> float:
    """Largest local mismatch, excluding only values below a global roundoff floor."""
    floor = 1e-13 * max(float(np.abs(a).max()), float(np.abs(b).max()), 1.0)
    return float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)))


def _check_native_perturbations(modes: ModeFunctions) -> None:
    """Reject saved native fields that do not obey GYRE's algebraic identities."""
    native = modes.native
    if native is None:
        raise ValueError("native GYRE perturbations are required")
    b = modes.background
    shape = (modes.n_modes, b.n_points)
    for name, values in vars(native).items():
        if values.shape != shape:
            raise ValueError(f"native GYRE field {name!r} has shape {values.shape}, expected {shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"native GYRE field {name!r} contains non-finite values")
    w2 = (modes.omega**2)[:, None]
    p_euler = b.rho * (w2 * b.r * modes.h - native.phi)
    p_lagrange = native.p_euler - b.rho * b.gravity * modes.f
    errors = {"eul_P": _relative_identity_error(native.p_euler, p_euler),
              "lag_P": _relative_identity_error(native.p_lagrange, p_lagrange)}
    worst = max(errors.values())
    # The stored collocation fields satisfy this much more tightly in normal
    # regions; retain a small margin for pressure nodes and the centre.
    if worst > 1e-7:
        detail = ", ".join(f"{name}={value:.2e}" for name, value in errors.items())
        raise ValueError(f"native GYRE perturbations are inconsistent with the selected mode/background ({detail})")


def mode_derivatives(modes: ModeFunctions) -> ModeDerivatives:
    r"""Evaluate radial slopes from the native GYRE perturbations (G = 1).

    The current repository-owned GYRE detail files carry ``eul_Phi``,
    ``deul_Phi``, ``eul_P`` and ``lag_P``.  Their canonical conversion is
    checked when :func:`mode_functions` loads them.  The saved Lagrangian
    pressure avoids re-integrating the rapidly oscillatory self-potential
    before evaluating the oscillation equations.  It changes only the
    interpolation slopes; the independent Galerkin Poisson solve is retained
    for the energy and nonlinear coefficients.

    For a synthetic ``ModeFunctions`` without these required source fields,
    call :func:`reconstruct_mode_derivatives` explicitly.
    """
    native = modes.native
    if native is None:
        raise ValueError("mode_derivatives requires native GYRE perturbations; use reconstruct_mode_derivatives "
                         "only for an explicit synthetic-data diagnostic")
    b = modes.background
    r, rho = b.r, b.rho
    f, h = modes.f, modes.h
    w2 = (modes.omega**2)[:, None]
    p_euler, p_lagrange = native.p_euler, native.p_lagrange
    divergence = -p_lagrange / (b.gamma1 * b.pressure)
    df = divergence - _over_r(2 * f - 6 * h, r)
    dh = _over_r(f - h, r) + _over_r(_over_r(b.As * p_lagrange / rho, r), r) / w2

    df_fd = np.empty_like(f)
    dh_fd = np.empty_like(h)
    for seg in b.segments:
        if seg.stop - seg.start < 3:
            df_fd[:, seg], dh_fd[:, seg] = df[:, seg], dh[:, seg]
            continue
        df_fd[:, seg] = np.gradient(f[:, seg], r[seg], axis=-1, edge_order=2)
        dh_fd[:, seg] = np.gradient(h[:, seg], r[seg], axis=-1, edge_order=2)
    out = ModeDerivatives(phi=native.phi, dphi=native.dphi, p_euler=p_euler, p_lagrange=p_lagrange,
                          divergence=divergence, df=df, dh=dh, df_fd=df_fd, dh_fd=dh_fd)
    for arr in vars(out).values():
        arr.flags.writeable = False
    return out


def reconstruct_mode_derivatives(modes: ModeFunctions) -> ModeDerivatives:
    r"""Explicit trapezoid-potential reconstruction for synthetic-data diagnostics.

    :math:`\Phi'=-\tfrac{4\pi}{5}(\mathcal A/r^3+r^2\mathcal B)` with
    :math:`\mathcal A=\int_0^r\rho s^3(2f+6h)ds`,
    :math:`\mathcal B=\int_r^R\rho s^{-2}(6h-3f)ds`, and
    :math:`d\Phi'/dr=-4\pi\rho f-\tfrac{4\pi}{5}(2r\mathcal B-3\mathcal A/r^4)`;
    then :math:`p'=\rho(\omega^2rh-\Phi')`, :math:`\delta p=p'-\rho gf`,
    :math:`d=-\delta p/(\Gamma_1p_0)`, :math:`f'=d-(2f-6h)/r` and
    :math:`h'=(f-h)/r+A_s\delta p/(\rho\omega^2r^2)`.
    """
    b = modes.background
    r, rho = b.r, b.rho
    f, h = modes.f, modes.h
    w2 = (modes.omega**2)[:, None]

    A = _cumulative_trapezoid(rho * r**3 * (2 * f + 6 * h), r)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(r > 0, rho * (6 * h - 3 * f) / r**2, 0.0)
    # rho s^-2 (6h - 3f) is finite at s = 0 because f, h ~ s; continue it from the interior
    if r[0] == 0 and r.size > 2:
        integrand[..., 0] = 2 * integrand[..., 1] - integrand[..., 2]
    B = _cumulative_trapezoid(integrand[..., ::-1], -r[::-1])[..., ::-1]   # int_r^R

    A_over_r3 = _over_r(_over_r(_over_r(A, r), r), r)
    phi = -(4 * np.pi / 5) * (A_over_r3 + r**2 * B)
    dphi = -4 * np.pi * rho * f - (4 * np.pi / 5) * (2 * r * B - 3 * _over_r(A_over_r3, r))

    p_euler = rho * (w2 * r * h - phi)
    p_lagrange = p_euler - rho * b.gravity * f
    divergence = -p_lagrange / (b.gamma1 * b.pressure)
    df = divergence - _over_r(2 * f - 6 * h, r)
    dh = _over_r(f - h, r) + _over_r(_over_r(b.As * p_lagrange / rho, r), r) / w2

    df_fd = np.empty_like(f)
    dh_fd = np.empty_like(h)
    for seg in b.segments:
        if seg.stop - seg.start < 3:
            df_fd[:, seg], dh_fd[:, seg] = df[:, seg], dh[:, seg]
            continue
        df_fd[:, seg] = np.gradient(f[:, seg], r[seg], axis=-1, edge_order=2)
        dh_fd[:, seg] = np.gradient(h[:, seg], r[seg], axis=-1, edge_order=2)
    out = ModeDerivatives(phi=phi, dphi=dphi, p_euler=p_euler, p_lagrange=p_lagrange,
                          divergence=divergence, df=df, dh=dh, df_fd=df_fd, dh_fd=dh_fd)
    for arr in vars(out).values():
        arr.flags.writeable = False
    return out

r"""Adiabatic EOS derivatives for the nonlinear pressure terms.

:math:`\Gamma_1'=(\partial\Gamma_1/\partial\ln\rho)_{s,X}` is read from an
explicitly selected MESA table (normally the repository's
``mesa/mams/models/<star>/pulse_extras.dat``), column ``dGamma1_dlnRho_s``, on MESA's own
zones. Every MESA zone is
a point of GYRE's grid; GYRE inserted the rest, so :func:`mesa_dgamma1` checks that
:math:`\Gamma_1` agrees exactly at the shared points and fills the inserted ones by
monotone cubic interpolation in :math:`x=r/R` (which reproduces GYRE's own
:math:`\Gamma_1` there to :math:`10^{-7}`). :math:`\Gamma_1''` is not supplied,
so the canonical matcher builds cubic couplings by default; a direct quartic
match needs an explicit closure.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.interpolate import PchipInterpolator

from .profiles import ModeFunctions, _sha256


def _shared_grid_indices(gyre_x: np.ndarray, mesa_x: np.ndarray, *, tol: float = 1e-14) -> np.ndarray:
    """Map every stable MESA row to its GYRE point, preserving interface sides.

    Both files retain a radius twice at a composition interface.  A plain
    ``searchsorted`` maps both MESA rows to the left side and can compare the
    right-side EOS state to the wrong material.  Match equal-radius occurrences
    in their on-file (stable sorted) order instead.
    """
    out = np.empty(mesa_x.size, dtype=int)
    used = np.zeros(gyre_x.size, dtype=bool)
    for j, value in enumerate(mesa_x):
        hits = np.flatnonzero((np.abs(gyre_x - value) <= tol) & ~used)
        if not hits.size:
            raise ValueError("MESA zones are not all on GYRE's grid, including interface sides")
        out[j] = hits[0]
        used[hits[0]] = True
    return out


def _interpolate_by_gyre_segments(gyre_x: np.ndarray, mesa_x: np.ndarray, mesa_y: np.ndarray,
                                  mesa_indices: np.ndarray, segments: list[slice]) -> np.ndarray:
    """PCHIP only within smooth GYRE pieces; never interpolate across an interface."""
    out = np.empty_like(gyre_x, dtype=float)
    for seg in segments:
        take = (mesa_indices >= seg.start) & (mesa_indices < seg.stop)
        x, y = mesa_x[take], mesa_y[take]
        if x.size < 2:
            raise ValueError("MESA EOS table has fewer than two points in a smooth GYRE segment")
        if np.any(np.diff(x) <= 0):
            raise ValueError("MESA EOS rows are not strictly ordered within a smooth GYRE segment")
        if x[0] > gyre_x[seg.start] + 1e-14 or x[-1] < gyre_x[seg.stop - 1] - 1e-14:
            raise ValueError("MESA EOS table does not cover a smooth GYRE segment")
        out[seg] = PchipInterpolator(x, y)(gyre_x[seg])
    out[mesa_indices] = mesa_y
    return out


def pulse_extras_path(name: str, root: str | None = None) -> str:
    """The EOS table below ``root`` for ``name``.

    There is deliberately no machine-local fallback.  Callers either pass a
    path directly, a root, or use :func:`bintides.matching.build.build_couplings`,
    which uses the repository's ``mesa/mams/models/<star>`` table.
    """
    if root is None:
        root = os.environ.get("BINTIDES_MESA_EOS_DIR")
    if not root:
        raise ValueError("no MESA EOS root: pass path=..., root=..., or set "
                         "BINTIDES_MESA_EOS_DIR")
    return os.path.join(os.path.abspath(os.path.expanduser(root)), name, "pulse_extras.dat")


def mesa_dgamma1(modes: ModeFunctions, path: str | None = None,
                 root: str | None = None) -> tuple[np.ndarray, dict]:
    r""":math:`\Gamma_1'` on the background grid, and a provenance record.

    Raises if the file is missing, if it identifies a different MESA model,
    if a MESA zone is not on GYRE's grid, or if density or
    :math:`\Gamma_1` differs at a shared point.  MESA supplies no
    :math:`\Gamma_1''` in this data set.
    """
    b = modes.background
    if path is not None and root is not None:
        raise ValueError("pass either path or root to mesa_dgamma1, not both")
    path = pulse_extras_path(b.name, root) if path is None else os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no MESA EOS derivatives for {b.name!r}: {path}")
    with open(path) as fh:
        identity = fh.readline().lstrip("#").split()
        columns = fh.readline().lstrip("#").split()
    try:
        identity_columns = [v.rstrip(":") for v in identity[:4]]
        identity_values = [float(v) for v in identity[4:]]
        ident = dict(zip(identity_columns, identity_values))
        required = {"M", "R"}
        if not required <= set(ident):
            raise ValueError
    except ValueError:
        raise ValueError(f"{path}: first header must identify M and R") from None
    data = np.atleast_2d(np.loadtxt(path, comments="#"))
    col = {name: k for k, name in enumerate(columns)}
    required = {"r", "rho", "Gamma_1", "dGamma1_dlnRho_s"}
    missing = sorted(required - set(col))
    if missing:
        raise ValueError(f"{path}: missing EOS columns {missing}")
    if b.mass_cgs is None or b.radius_cgs is None or b.density_unit_cgs is None:
        raise ValueError("the GYRE background has no cgs identity needed to validate a MESA EOS table")
    if not np.isclose(ident["M"], b.mass_cgs, rtol=1e-10, atol=0):
        raise ValueError(f"{path}: MESA mass {ident['M']:.9e} does not match GYRE model "
                         f"{b.mass_cgs:.9e} g")
    if not np.isclose(ident["R"], b.radius_cgs, rtol=1e-10, atol=0):
        raise ValueError(f"{path}: MESA radius {ident['R']:.9e} does not match GYRE model "
                         f"{b.radius_cgs:.9e} cm")
    R_cm = ident["R"]
    x = data[:, col["r"]] / R_cm
    if not (np.all(np.isfinite(data)) and np.all(np.diff(x) >= 0)):
        raise ValueError(f"{path}: EOS table must be finite with nondecreasing radius")
    order = np.argsort(x, kind="stable")
    x, rho, gamma1, dgamma1 = (x[order], data[order, col["rho"]], data[order, col["Gamma_1"]],
                               data[order, col["dGamma1_dlnRho_s"]])
    if x[0] > b.x[0] + 1e-14 or x[-1] < b.x[-1] - 1e-14:
        raise ValueError(f"{path}: MESA radial range [{x[0]:.16g}, {x[-1]:.16g}] does not cover "
                         f"GYRE's [{b.x[0]:.16g}, {b.x[-1]:.16g}]")
    try:
        idx = _shared_grid_indices(b.x, x)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    if not np.allclose(b.gamma1[idx], gamma1, rtol=1e-12, atol=0):
        raise ValueError(f"{path}: Gamma_1 differs from GYRE's at shared points")
    if not np.allclose(b.rho[idx], rho / b.density_unit_cgs, rtol=1e-12, atol=0):
        raise ValueError(f"{path}: density differs from GYRE's at shared points")
    out = _interpolate_by_gyre_segments(b.x, x, dgamma1, idx, b.segments)
    return out, {"file": path, "sha256": _sha256(path), "column": "dGamma1_dlnRho_s",
                 "identity": {"mass_g": ident["M"], "radius_cm": ident["R"]},
                 "validated": ["M", "R", "radial_range", "rho", "Gamma_1"],
                 "interpolation": "pchip in r/R at GYRE-inserted points"}

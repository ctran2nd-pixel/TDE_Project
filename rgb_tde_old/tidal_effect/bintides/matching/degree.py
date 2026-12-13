r"""Fields of any spherical degree, and GYRE modes of degree 0 and 4.

The matching modules work with the :math:`\ell=2` multiplets of a body. The
elimination of the fast second-order response (:mod:`.elimination`) and its
checks need the same machinery for a general degree :math:`L`: a field

.. math:: \boldsymbol\eta=f(r)\,Y_{LM}\hat{\boldsymbol n}+h(r)\,\boldsymbol G_{LM},\qquad
          \boldsymbol G_{LM}=r\nabla Y_{LM},

has the displacement gradient :math:`A=f'M_1+h'M_2+(f/r)M_3+(h/r)M_4` with

.. math:: M_1=Y\hat n\hat n^{\sf T},\quad M_2=\boldsymbol G\hat n^{\sf T},\quad
          M_3=\hat n\boldsymbol G^{\sf T}+Y\mathsf P,\quad M_4=\boldsymbol G\hat n^{\sf T}+E_2,
          \qquad E_2=r^2\nabla\nabla Y_{LM}

(from :math:`\partial_j\boldsymbol G_i=(\hat n_j\boldsymbol G_i+E_{2,ij})/r`), and
:math:`\boldsymbol\eta/r=(f/r)Y\hat n+(h/r)\boldsymbol G`. :func:`degree_fields`
tabulates them exactly from :func:`.angular.harmonic_derivatives`; for
:math:`L=2` they equal :func:`.angular.mode_matrices` (tested).

:func:`load_degree_modes` reads GYRE modes of degree :math:`L` (``summary.l0.h5`` /
``summary.l4.h5`` beside the :math:`\ell=2` files) on their own grid, normalised to
unit inertia :math:`\int\rho_0r^2(f^2+L(L+1)h^2)dr=1`, with :math:`\delta p`,
:math:`\Phi'` and :math:`d\Phi'/dr` from GYRE's ``lag_P``, ``eul_P``, ``eul_Phi``,
``deul_Phi`` (units :math:`P`, :math:`P`, :math:`GM/R`, :math:`GM/R^2` for a displacement
in units of :math:`R`) and :math:`f',h'` from the oscillation equations of
THEORY.md II.5, which do not depend on :math:`\ell`.
"""

from __future__ import annotations

import functools
import os

import h5py
import numpy as np

from ..units import CodeUnits
from .angular import harmonic_derivatives
from .profiles import Background, ModeDerivatives, ModeFunctions, _over_r, _real, _sha256


@functools.lru_cache(maxsize=None)
def _fields_cached(L: int, key: bytes, shape: tuple):
    n = np.frombuffer(key).reshape(shape)
    Y = harmonic_derivatives(L, 0, n)[0]                      # (2L+1, K)
    G = harmonic_derivatives(L, 1, n)[0]                      # (2L+1, K, 3)
    E2 = harmonic_derivatives(L, 2, n)[0]                     # (2L+1, K, 3, 3)
    nt = n.T                                                   # (K, 3)
    nn = np.einsum("ki,kj->kij", nt, nt)
    P = np.eye(3)[None] - nn
    M = np.empty((4,) + E2.shape)
    M[0] = Y[:, :, None, None] * nn[None]
    M[1] = np.einsum("mki,kj->mkij", G, nt)
    M[2] = np.einsum("ki,mkj->mkij", nt, G) + Y[:, :, None, None] * P[None]
    M[3] = M[1] + E2
    v = np.zeros((4,) + G.shape)
    v[2] = Y[:, :, None] * nt[None]
    v[3] = G
    return M, v


def degree_fields(L: int, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Angular matrices ``M`` (4, 2L+1, K, 3, 3) and vectors ``v`` (4, 2L+1, K, 3) of a degree-``L``
    field at directions ``n`` (3, K); types multiply :math:`(f',h',f/r,h/r)` (``v`` is zero for the
    first two)."""
    n = np.ascontiguousarray(n, dtype=float)
    return _fields_cached(int(L), n.tobytes(), n.shape)


def gradient_factors(chi: np.ndarray, dchi: np.ndarray, d2chi: np.ndarray, r: np.ndarray) -> np.ndarray:
    r"""Radial factors :math:`(f',h',f/r,h/r)` of :math:`\boldsymbol\eta=\nabla(\chi Y_{LM})`
    (:math:`f=\chi'`, :math:`h=\chi/r`), shape ``(4,) + chi.shape``."""
    return np.stack([d2chi, dchi / r - chi / r**2, dchi / r, chi / r**2])


# ----------------------------------------------------------------------
# GYRE modes of degree L
# ----------------------------------------------------------------------
def _summary_name(L: int) -> str:
    return "summary.h5" if L == 2 else f"summary.l{L}.h5"


def load_degree_modes(star_dir: str, name: str, L: int, n_pg=None, units: CodeUnits | None = None):
    r"""``(ModeFunctions, ModeDerivatives)`` of the degree-``L`` GYRE modes of ``name``.

    ``n_pg``: the radial orders to keep (default all). The background is that of the
    files themselves (GYRE's grid for this degree), in code units.
    """
    units = CodeUnits() if units is None else units
    c = units.constants
    directory = os.path.join(os.path.expanduser(star_dir), name)
    summary = os.path.join(directory, _summary_name(L))
    with h5py.File(summary, "r") as f:
        orders = np.asarray(f["n_pg"][()], dtype=int)
        M_g, R_cm = float(np.ravel(f["M_star"][()])[0]), float(np.ravel(f["R_star"][()])[0])
    keep = orders if n_pg is None else np.asarray(n_pg, dtype=int)
    M, R = M_g / c.msun_g, R_cm / c.rsun_cm
    sources = {os.path.basename(summary): _sha256(summary)}
    cols = {k: [] for k in ("xi_r", "xi_h", "lag_P", "eul_P", "eul_Phi", "deul_Phi", "omega")}
    base = None
    for n in keep:
        path = os.path.join(directory, f"detail.l{L}.n{int(n):+d}.h5")
        sources[os.path.basename(path)] = _sha256(path)
        with h5py.File(path, "r") as f:
            if base is None:
                base = {k: np.asarray(f[k][()], dtype=float) for k in ("x", "rho", "M_r", "Gamma_1", "As", "V_2", "c_1")}
            elif not np.array_equal(base["x"], f["x"][()]):
                raise ValueError(f"{path}: grid differs from the other degree-{L} modes")
            for k in ("xi_r", "xi_h", "lag_P", "eul_P", "eul_Phi", "deul_Phi"):
                cols[k].append(_real(f[k]))
            om = np.asarray(f.attrs["omega"]).tolist()
            cols["omega"].append(float(om[0] if isinstance(om, (list, tuple)) else om))
    x = base["x"]
    r = R * x
    rho = base["rho"] / (c.msun_g / c.rsun_cm**3)
    M_r = base["M_r"] / c.msun_g
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(r > 0, M_r / r**2, 0.0)
    p = M * rho / (R * base["c_1"] * base["V_2"])
    bg = Background(name=name, mass=M, radius=R, x=x, r=r, rho=rho, pressure=p, gamma1=base["Gamma_1"],
                    M_r=M_r, gravity=g, V=base["V_2"] * x**2, As=base["As"], c1=base["c_1"], sources=sources)
    xr, xh = np.array(cols["xi_r"]), np.array(cols["xi_h"])
    w = np.zeros_like(r)
    dr = np.diff(r)
    w[:-1] += 0.5 * dr
    w[1:] += 0.5 * dr
    inertia = np.einsum("r,nr->n", w * rho * r**2, xr**2 + L * (L + 1) * xh**2)
    alpha = 1.0 / np.sqrt(inertia)                                  # displacement per unit amplitude / xi
    f, h = xr * alpha[:, None], xh * alpha[:, None]
    scale = (alpha / R)[:, None]                                    # GYRE perturbations are per xi in units of R
    omega = np.array(cols["omega"]) * np.sqrt(M / R**3)
    modes = ModeFunctions(background=bg, n_pg=keep, omega=omega, f=f, h=h)
    p_lag = np.array(cols["lag_P"]) * scale * p
    p_eul = np.array(cols["eul_P"]) * scale * p
    phi = np.array(cols["eul_Phi"]) * scale * (M / R)
    dphi = np.array(cols["deul_Phi"]) * scale * (M / R**2)
    div = -p_lag / (bg.gamma1 * p)
    df = div - _over_r(2 * f - L * (L + 1) * h, r)
    w2 = (omega**2)[:, None]
    dh = _over_r(f - h, r) + _over_r(_over_r(bg.As * p_lag / rho, r), r) / w2
    df_fd = np.gradient(f, r, axis=-1, edge_order=2)
    dh_fd = np.gradient(h, r, axis=-1, edge_order=2)
    derivs = ModeDerivatives(phi=phi, dphi=dphi, p_euler=p_eul, p_lagrange=p_lag, divergence=div,
                             df=df, dh=dh, df_fd=df_fd, dh_fd=dh_fd)
    return modes, derivs

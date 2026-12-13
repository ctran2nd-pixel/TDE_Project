r"""Stellar structure and :math:`\ell=2` oscillation modes.

Design note
-----------
A :class:`Star` knows nothing about the black hole. It is a pure stellar object,
carrying everything in **stellar units** (:math:`G=M_\star=R_\star=1`) because
that is what ``GYRE`` naturally produces and what makes the overlap integrals
dimensionless. Coupling to a black hole happens later, through a
:class:`~pertde.units.UnitSystem`.

This separation is deliberate and is one of the concrete improvements over the
published code, where the stellar data, the black hole mass and the orbit all
live on one object and are converted inline. Here a star can be loaded once and
reused across an entire spin/pericentre scan.

What the model needs from a star
--------------------------------
Exactly five things:

* :math:`\rho(r)` and :math:`m(r)` — the structure, for the binding energy;
* :math:`\omega_n` — eigenfrequencies;
* :math:`\mathcal N_n = \int\rho\,(r^2\xi_r^2 + 6r^2\xi_h^2)\,\dd r` — mode norms;
* :math:`\mathcal D_n = \int\rho\,(r^3\xi_r + 3r^3\xi_h)\,\dd r` — tidal overlaps;
* :math:`\xi_r^{(n)},\ \xi_h^{(n)}` — eigenfunctions, for the debris displacement.

Only two combinations survive into observables,
:math:`\mathcal D_n^2/\mathcal N_n` and
:math:`(\mathcal D_n/\mathcal N_n)\,\xi^{(n)}`, both invariant under the
arbitrary rescaling ``GYRE`` applies to its eigenfunctions. That invariance is
asserted in the test suite; if it fails, an overlap integral has the wrong power
of :math:`\xi`.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field, replace

import h5py
import numpy as np

from .units import MSUN_G

#: In-process cache of loaded stars, keyed by absolute directory. Reading 33
#: HDF5 files takes about a second; a spin/pericentre scan would otherwise pay
#: that on every point.
_STAR_CACHE: dict[str, "Star"] = {}


def _real(dataset) -> np.ndarray:
    """Read a ``GYRE`` dataset that may be stored as a compound ``(re, im)`` type."""
    arr = dataset[:]
    if arr.dtype.names is not None and "re" in arr.dtype.names:
        return np.asarray(arr["re"], dtype=float)
    return np.asarray(arr, dtype=float)


def _mesa_header_scale(star_dir: str) -> tuple[float, float]:
    """Return ``(M_star_g, R_star_cm)`` from the header of ``<name>.mesa``.

    Fallback for a ``summary.h5`` without ``M_star``/``R_star``. A MESA format
    101 header reads ``n_zones  M[g]  R[cm]  L[erg/s]  101``; fields 1 and 2 are
    the scale, exactly as the binary-tides converter reads them.
    """
    name = os.path.basename(os.path.normpath(star_dir))
    path = os.path.join(star_dir, f"{name}.mesa")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"summary.h5 in {star_dir!r} has no M_star/R_star and the MESA "
            f"fallback {os.path.basename(path)} is missing")
    with open(path) as handle:
        header = handle.readline().split()
    if len(header) < 5 or header[4] != "101":
        raise ValueError(
            f"{path}: expected a MESA format-101 header "
            f"'n M[g] R[cm] L 101', got {' '.join(header)!r}")
    return float(header[1]), float(header[2])


def _enclosed_mass_from_c1(f, x: np.ndarray, M_star_g: float, path: str) -> np.ndarray:
    r"""Enclosed mass in grams from GYRE's :math:`c_1 = x^3/(m/M_\star)`.

    Fallback for a detail file without ``M_r``:
    :math:`M_r = M_\star x^3/c_1`, the binary-tides converter's formula.
    """
    if "c_1" not in f:
        raise ValueError(f"{path}: neither M_r nor c_1 present; cannot build m(r)")
    c_1 = _real(f["c_1"])
    if np.any(c_1 <= 0):
        raise ValueError(f"{path}: non-positive c_1, cannot infer the enclosed mass")
    return M_star_g * x**3 / c_1


@dataclass(frozen=True)
class Star:
    r"""A stellar model and its :math:`\ell=2` adiabatic oscillation modes.

    All attributes are in stellar units (:math:`G=M_\star=R_\star=1`) except
    ``M_star_g`` and ``R_star_cm``, which carry the physical scale.

    Frozen: a star is an input, and an input that mutates mid-scan is a bug you
    will not find. Use :func:`dataclasses.replace` to derive a variant (the
    normalisation-invariance test does exactly that).
    """

    name: str
    x: np.ndarray            #: radial grid, :math:`r/R_\star`, from 0 to 1
    rho: np.ndarray          #: density in :math:`M_\star/R_\star^3`
    m: np.ndarray            #: enclosed mass in :math:`M_\star`
    omega: np.ndarray        #: eigenfrequencies in :math:`\sqrt{GM_\star/R_\star^3}`
    n_pg: np.ndarray         #: radial orders: ``<0`` g, ``0`` f, ``>0`` p
    xi_r: np.ndarray         #: shape ``(n_modes, n_radial)``
    xi_h: np.ndarray         #: shape ``(n_modes, n_radial)``
    M_star_g: float
    R_star_cm: float
    source_dir: str = ""

    norm: np.ndarray = field(init=False)      #: :math:`\mathcal N_n`
    overlap: np.ndarray = field(init=False)   #: :math:`\mathcal D_n`
    U_bind: float = field(init=False)         #: :math:`|U|` in :math:`GM_\star^2/R_\star`

    def __post_init__(self) -> None:
        norm, overlap = self._compute_overlaps()
        # frozen dataclass: assign through object.__setattr__
        object.__setattr__(self, "norm", norm)
        object.__setattr__(self, "overlap", overlap)
        object.__setattr__(self, "U_bind", self._binding_energy())
        self._validate()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, star_dir: str, use_cache: bool = True) -> "Star":
        """Load a ``GYRE`` stellar model from ``star_dir``.

        Parameters
        ----------
        star_dir
            Directory holding ``summary.h5`` and ``detail.l2.n*.h5``.
        use_cache
            Reuse an already-loaded star for the same directory. Safe because
            :class:`Star` is frozen.

        Notes
        -----
        If ``summary.h5`` lacks ``M_star``/``R_star`` the scale is read from the
        MESA header ``<name>.mesa``; if a detail file lacks ``M_r`` it is
        rebuilt as :math:`M_\\star x^3/c_1`. Both fallbacks reproduce the
        binary-tides converter, and are needed for ``MAMS0p4Msun``.
        """
        key = os.path.abspath(os.path.expanduser(star_dir))
        if use_cache and key in _STAR_CACHE:
            return _STAR_CACHE[key]

        summary_path = os.path.join(key, "summary.h5")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(
                f"no summary.h5 in {key!r}; expected a GYRE model directory such "
                "as .../star-files/MAMS1Msun"
            )

        with h5py.File(summary_path, "r") as f:
            n_pg = np.asarray(f["n_pg"][:], dtype=int)
            omega = _real(f["omega"])
            M_star_g = float(f["M_star"][0]) if "M_star" in f else None
            R_star_cm = float(f["R_star"][0]) if "R_star" in f else None
        if M_star_g is None or R_star_cm is None:
            # Some GYRE runs (MAMS0p4Msun) omit the scale from summary.h5; the
            # MESA model it was computed from carries it in its header.
            mesa_mass_g, mesa_radius_cm = _mesa_header_scale(key)
            M_star_g = mesa_mass_g if M_star_g is None else M_star_g
            R_star_cm = mesa_radius_cm if R_star_cm is None else R_star_cm

        details = []
        for n in n_pg:
            path = os.path.join(key, f"detail.l2.n{int(n):+d}.h5")
            if not os.path.exists(path):
                have = len(glob.glob(os.path.join(key, "detail.l2.n*.h5")))
                raise FileNotFoundError(
                    f"summary.h5 lists n_pg={int(n)} but {os.path.basename(path)} "
                    f"is missing ({have} detail files present in {key})"
                )
            with h5py.File(path, "r") as f:
                x_mode = np.asarray(f["x"][:], dtype=float)
                details.append({
                    "x": x_mode,
                    "rho": np.asarray(f["rho"][:], dtype=float),
                    "M_r": (np.asarray(f["M_r"][:], dtype=float) if "M_r" in f
                            else _enclosed_mass_from_c1(f, x_mode, M_star_g, path)),
                    "xi_r": _real(f["xi_r"]),
                    "xi_h": _real(f["xi_h"]),
                })

        x = details[0]["x"]
        for k, d in enumerate(details[1:], 1):
            if d["x"].shape != x.shape or not np.allclose(d["x"], x):
                raise ValueError(
                    f"mode {int(n_pg[k])} uses a different radial grid; this "
                    "implementation assumes one common grid for all modes"
                )

        star = cls(
            name=os.path.basename(os.path.normpath(key)),
            x=x,
            rho=details[0]["rho"] * R_star_cm**3 / M_star_g,   # CGS -> M*/R*^3
            m=details[0]["M_r"] / M_star_g,                    # CGS -> M*
            omega=omega,
            n_pg=n_pg,
            xi_r=np.array([d["xi_r"] for d in details]),
            xi_h=np.array([d["xi_h"] for d in details]),
            M_star_g=M_star_g,
            R_star_cm=R_star_cm,
            source_dir=key,
        )
        if use_cache:
            _STAR_CACHE[key] = star
        return star

    # ------------------------------------------------------------------
    # derived quantities
    # ------------------------------------------------------------------
    def _compute_overlaps(self) -> tuple[np.ndarray, np.ndarray]:
        r"""Return :math:`(\mathcal N_n, \mathcal D_n)`.

        .. math::
           \mathcal N_n &= \int_0^1 \rho\,(r^2\xi_r^2 + 6\,r^2\xi_h^2)\,\dd r, \\
           \mathcal D_n &= \int_0^1 \rho\,(r^3\xi_r + 3\,r^3\xi_h)\,\dd r.

        The 6 and the 3 are :math:`\ell(\ell+1)` and :math:`\ell+1` at
        :math:`\ell=2`, from the angular integrals of the vector spherical
        harmonics.
        """
        x, rho = self.x, self.rho
        norm = np.trapz(
            rho * (x**2 * self.xi_r**2 + 6.0 * (x * self.xi_h) ** 2), x, axis=1)
        overlap = np.trapz(
            rho * (x**3 * self.xi_r + 3.0 * x**3 * self.xi_h), x, axis=1)
        return norm, overlap

    def _binding_energy(self) -> float:
        r"""Return :math:`|U| = \int 4\pi r\,\rho\,m\,\dd r` in :math:`GM_\star^2/R_\star`.

        Equals :math:`3/5` for a uniform sphere and exceeds it for any centrally
        concentrated star, which is a free check on the density conversion.
        """
        return float(np.trapz(4.0 * np.pi * self.x * self.rho * self.m, self.x))

    def _validate(self) -> None:
        """Cheap structural checks, run at construction so failures are early."""
        problems = []
        dx = np.diff(self.x)
        if np.any(dx < 0):
            problems.append("radial grid decreases somewhere")
        # Repeated radii are legitimate: GYRE emits a double point at a
        # composition or convective boundary to represent a discontinuity.
        # MAMS2Msun has one, at x = 0.0936. Trapezoidal integration handles them
        # correctly (a zero-width interval contributes nothing), so this is
        # informational -- but a grid that is mostly duplicates is a broken file.
        n_dup = int(np.sum(dx == 0))
        if n_dup > 0.01 * len(self.x):
            problems.append(
                f"{n_dup} repeated radii out of {len(self.x)} grid points, "
                "which is too many to be boundary discontinuities")
        if abs(self.m[-1] - 1.0) > 1e-6:
            problems.append(f"enclosed mass reaches {self.m[-1]:.6f}, expected 1")
        if np.any(self.omega <= 0):
            problems.append("non-positive eigenfrequency")
        if np.any(self.norm <= 0):
            problems.append("non-positive mode norm")
        if self.U_bind <= 0.6:
            problems.append(
                f"|U| = {self.U_bind:.4f} <= 3/5, impossible for a centrally "
                "concentrated star: check the density unit conversion")
        if len(self.mode_indices("f")) != 1:
            problems.append(
                f"expected exactly one f mode, found {len(self.mode_indices('f'))}")
        if problems:
            raise ValueError(
                f"stellar model {self.name!r} failed validation:\n  - "
                + "\n  - ".join(problems))

    # ------------------------------------------------------------------
    # accessors
    # ------------------------------------------------------------------
    @property
    def n_modes(self) -> int:
        return len(self.omega)

    @property
    def M_star_msun(self) -> float:
        return self.M_star_g / MSUN_G

    def mode_indices(self, kind: str = "all") -> np.ndarray:
        """Indices of a mode family: ``'all'``, ``'g'``, ``'f'`` or ``'p'``."""
        if kind == "all":
            return np.arange(self.n_modes)
        if kind == "g":
            return np.where(self.n_pg < 0)[0]
        if kind == "f":
            return np.where(self.n_pg == 0)[0]
        if kind == "p":
            return np.where(self.n_pg > 0)[0]
        raise ValueError(f"unknown mode family {kind!r}; use 'all', 'g', 'f' or 'p'")

    def overlap_ratio(self) -> np.ndarray:
        r""":math:`\mathcal D_n^2/\mathcal N_n`, the invariant that drives the quadrupole."""
        return self.overlap**2 / self.norm

    def rescaled(self, factors: np.ndarray) -> "Star":
        """Return a copy with eigenfunctions rescaled mode by mode.

        Only used to assert that observables are invariant under ``GYRE``'s
        arbitrary normalisation choice.
        """
        factors = np.asarray(factors, dtype=float)
        return replace(self,
                       xi_r=self.xi_r * factors[:, None],
                       xi_h=self.xi_h * factors[:, None])

    def summary(self) -> str:
        f = self.mode_indices("f")[0]
        return "\n".join([
            f"star          : {self.name}",
            f"M_star        : {self.M_star_msun:.4f} Msun",
            f"R_star        : {self.R_star_cm:.4e} cm",
            f"grid points   : {len(self.x)}",
            f"modes (l=2)   : {self.n_modes}  "
            f"[g:{len(self.mode_indices('g'))} f:1 p:{len(self.mode_indices('p'))}]",
            f"|U|           : {self.U_bind:.6f}  GM*^2/R*",
            f"omega_f       : {self.omega[f]:.6f}  sqrt(GM*/R*^3)",
            f"D^2/N (f)     : {self.overlap_ratio()[f]:.6e}",
        ])


def load_gamma_table(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the ``M-gamma.txt`` calibration table.

    Returns ``(masses, gammas)`` sorted by mass.
    """
    masses, gammas = np.loadtxt(path, unpack=True)
    order = np.argsort(masses)
    return masses[order], gammas[order]


def gamma_of_mass(M_star_msun: float, table_path: str,
                  edge_tol: float = 0.01) -> float:
    r"""Interpolate the disruption coefficient :math:`\gamma` for a stellar mass.

    The disruption criterion is :math:`E_Q = \gamma|U|`. There is no
    first-principles value for :math:`\gamma`: it is fitted, once per stellar
    mass, against hydrodynamical simulations, and it is the only place
    simulation input enters the model.

    Parameters
    ----------
    edge_tol
        Relative tolerance for clamping just outside the tabulated range.
        Needed because the stellar models are named for their nominal mass but
        carry a slightly different one: ``MAMS8Msun`` actually masses
        :math:`8.00004\,M_\odot`, five parts in :math:`10^6` past the last table
        entry. Clamping there is obviously intended; extrapolating to
        :math:`20\,M_\odot` is not.

    Raises
    ------
    ValueError
        If the mass lies more than ``edge_tol`` outside the tabulated range.
        The published code extrapolates flat via :func:`numpy.interp` with no
        limit, silently returning the endpoint value for any mass whatsoever;
        a calibration constant used outside its calibration is not a
        calibration, so beyond the tolerance we refuse.
    """
    masses, gammas = load_gamma_table(table_path)
    lo, hi = masses[0], masses[-1]
    if not (lo * (1 - edge_tol) <= M_star_msun <= hi * (1 + edge_tol)):
        raise ValueError(
            f"stellar mass {M_star_msun:.4f} Msun is outside the calibrated range "
            f"[{lo}, {hi}] of {os.path.basename(table_path)} by more than "
            f"{edge_tol:.1%}; gamma would be an extrapolation"
        )
    return float(np.interp(np.clip(M_star_msun, lo, hi), masses, gammas))

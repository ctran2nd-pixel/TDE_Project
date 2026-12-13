r"""The two bodies -- stellar modes in code units -- and the binary they form.

A :class:`TidalBody` is one star as the binary dynamics see it: a mass, a
radius, and a list of :math:`\ell=2` radial modes, each with a frequency
:math:`\omega_n`, a norm :math:`N_n` and a tidal overlap :math:`D_n` taken from
a :class:`pertde.star.Star` (same integrals, same loader). A :class:`Binary` is
two of them plus the bookkeeping that lays both mode lists out in one state
vector, body 1's modes first.

The canonical variables
-----------------------
Each radial mode of body :math:`A` carries an STF amplitude :math:`q_{An}`
(THEORY.md). The solver absorbs the normalisation into

.. math::
   K_{An} = \frac{8\pi}{15}M_AR_A^2N_{An}, \qquad
   u_{An} = {\rm sgn}(D_{An})\sqrt{K_{An}}\,q_{An}, \qquad
   p_{An} = \dot u_{An},

.. math::
   c_{An} = \sqrt{\frac{32\pi}{15}M_AR_A^2\frac{D_{An}^2}{N_{An}}} \ge 0,
   \qquad Q_A = \sum_n c_{An}u_{An},

so each mode is a unit-mass oscillator with energy
:math:`\tfrac12(p:p+\omega^2u:u)` and the quadrupole is a plain weighted sum.
The free identity behind the last equation,

.. math:: c_{An}\,{\rm sgn}(D_{An})\sqrt{K_{An}} = \frac{16\pi}{15}M_AR_A^2D_{An},

is :meth:`TidalBody.coupling_identity_error`, checked at construction. The
static response gives the deformability and Love number,

.. math:: \lambda_A = \sum_n\frac{c_{An}^2}{2\omega_{An}^2}, \qquad
          k_{2,A} = \frac{3\lambda_A}{2R_A^5},

and :math:`k_2` equals :math:`\tfrac32` pertde's ``love_number`` exactly,
because the two are the same sum in different units.

Design notes
------------
* **Normalisation invariance.** ``GYRE`` normalises eigenfunctions arbitrarily.
  Rescaling mode :math:`n` by :math:`a\ne0` sends :math:`N\to a^2N`,
  :math:`D\to aD`, :math:`q\to q/a`; then :math:`c`, :math:`\lambda` and
  :math:`u` are unchanged -- :math:`u` including its sign, because
  :math:`{\rm sgn}(aD)\,|a|=a\,{\rm sgn}(D)`. That is why :math:`u` carries the
  sign of :math:`D`: the whole trajectory is invariant, not just the
  observables (:meth:`TidalBody.rescaled` exists to assert it). A mode with
  :math:`D=0` is never forced; its sign is taken as +1 so that
  :math:`q\leftrightarrow u` stays invertible (no supplied model has one).
* **Two kinds of point mass.** ``TidalBody.from_star(star, kind="none")`` is the
  original code's control (real mass, radius and :math:`|U|`, no modes);
  :meth:`TidalBody.point_mass` builds one from numbers, :math:`|U|` unknown.
* **The record travels with the run.** :meth:`Binary.spec` stores the mode data
  actually integrated; :meth:`Binary.from_spec` reloads the stars and refuses if
  the files no longer reproduce them -- a renamed model, other constants or a
  rescaled body would otherwise silently re-run a different system.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace

import numpy as np
from pertde.star import Star

from .stf import field_components, field_rate_components
from .types import StateLayout, check_modes, per_row
from .units import CodeUnits, Constants

#: Mode families a body can retain; ``"none"`` keeps only mass and radius.
MODE_KINDS: tuple[str, ...] = ("all", "g", "f", "p", "none")

#: Current, repository-owned GYRE models (``<repo>/results/gyre_results/mams``).
#: Historical PerTDE models must be selected explicitly (``star_dir=...``)
#: when reproducing their results.
DEFAULT_STAR_DIR = os.path.abspath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "results", "gyre_results", "mams"))

#: The arrays a :class:`TidalBody` carries per mode, in spec order.
_MODE_ARRAYS = ("n_pg", "omega", "norm", "overlap", "xi_r_surface", "xi_h_surface")


# ----------------------------------------------------------------------
# loading stellar models
# ----------------------------------------------------------------------
def default_star_dir() -> str:
    """Directory holding one sub-directory per GYRE model.

    This is the repository's current GYRE collection unless
    ``$BINTIDES_STAR_DIR`` explicitly selects another collection.  bintides
    deliberately does not inherit pertde's ``PERTDE_STAR_DIR`` or
    ``PERTDE_STAR_FILES``: those variables commonly select the historical
    PerTDE files, whose mode sets are different.
    """
    path = os.environ.get("BINTIDES_STAR_DIR") or DEFAULT_STAR_DIR
    return os.path.abspath(os.path.expanduser(path))


def available_stars(star_dir: str | None = None) -> list[str]:
    """Names of the models in ``star_dir`` (those with a ``summary.h5``), sorted."""
    base = (os.path.abspath(os.path.expanduser(star_dir))
            if star_dir is not None else default_star_dir())
    if not os.path.isdir(base):
        return []
    return sorted(name for name in os.listdir(base)
                  if os.path.isfile(os.path.join(base, name, "summary.h5")))


def load_star(name: str, star_dir: str | None = None, *, use_cache: bool = False) -> Star:
    """Load the GYRE model ``name`` through :meth:`pertde.star.Star.load`.

    Parameters
    ----------
    name
        Model directory name, e.g. ``"MAMS0p15Msun"``.
    star_dir
        Parent directory of the models; default :func:`default_star_dir`.
    use_cache
        Forwarded to :meth:`pertde.star.Star.load`.  Defaults to ``False`` so
        a bintides run never silently reuses a model loaded before its GYRE
        files changed.  Long scans may explicitly opt into pertde's in-process
        cache after fixing their input collection.

    Raises
    ------
    FileNotFoundError
        If the model is absent, listing the models that are present.
    """
    base = (os.path.abspath(os.path.expanduser(star_dir))
            if star_dir is not None else default_star_dir())
    path = os.path.join(base, name)
    if not os.path.isfile(os.path.join(path, "summary.h5")):
        have = available_stars(base)
        raise FileNotFoundError(
            f"no GYRE model {name!r} in {base!r}; available: {have or 'none'}")
    return Star.load(path, use_cache=use_cache)


#: Prefix of a ``kind`` that names explicit radial orders, e.g. ``"n_pg:-1,0,1"``.
MODE_SET_PREFIX = "n_pg:"


def mode_set(orders) -> str:
    """The ``kind`` string that retains exactly the radial orders ``orders``.

    ``mode_set([0, -2, 1])`` gives ``"n_pg:-2,0,1"``. The modes keep the order
    they have in the stellar model, whatever order ``orders`` is given in.
    """
    try:
        values = sorted({int(o) for o in orders})
    except (TypeError, ValueError):
        raise ValueError(f"mode orders must be integers, got {orders!r}") from None
    if not values:
        raise ValueError("a mode set needs at least one radial order; use kind='none' "
                         "for a body without modes")
    return MODE_SET_PREFIX + ",".join(str(v) for v in values)


def _parse_mode_set(kind: str) -> tuple[int, ...] | None:
    """The radial orders of an explicit ``"n_pg:..."`` kind, or None for a family name."""
    if not kind.startswith(MODE_SET_PREFIX):
        return None
    try:
        orders = tuple(int(v) for v in kind[len(MODE_SET_PREFIX):].split(","))
    except ValueError:
        raise ValueError(f"malformed mode set {kind!r}; build it with mode_set()") from None
    if kind != mode_set(orders):
        raise ValueError(f"mode set {kind!r} is not in canonical form {mode_set(orders)!r}")
    return orders


def normalize_kind(kind) -> str:
    """A family name, a canonical ``"n_pg:..."`` string, or a sequence of orders as one."""
    if isinstance(kind, str):
        if kind in MODE_KINDS:
            return kind
        if _parse_mode_set(kind) is not None:
            return kind
        raise ValueError(f"unknown mode family {kind!r}; use one of {MODE_KINDS} or "
                         "mode_set([...]) for explicit radial orders")
    return mode_set(kind)


def _mode_selection(n_pg: np.ndarray, kind: str) -> np.ndarray:
    """Indices of the modes of family ``kind`` (or of an explicit mode set), in the input order."""
    n_pg = np.asarray(n_pg)
    orders = _parse_mode_set(kind) if isinstance(kind, str) else None
    if orders is not None:
        missing = sorted(set(orders) - set(n_pg.tolist()))
        if missing:
            raise ValueError(f"no mode with radial order {missing}; available "
                             f"{sorted(n_pg.tolist())}")
        return np.flatnonzero(np.isin(n_pg, orders))
    if kind == "all":
        return np.arange(n_pg.size)
    if kind == "g":
        return np.flatnonzero(n_pg < 0)
    if kind == "f":
        return np.flatnonzero(n_pg == 0)
    if kind == "p":
        return np.flatnonzero(n_pg > 0)
    if kind == "none":
        return np.zeros(0, dtype=int)
    raise ValueError(f"unknown mode family {kind!r}; use one of {MODE_KINDS}")


def _frozen(a, dtype=float) -> np.ndarray:
    """A read-only 1D copy: bodies are inputs and must not change mid-run."""
    out = np.array(a, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"expected a 1D array, got shape {out.shape}")
    out.flags.writeable = False
    return out


# ----------------------------------------------------------------------
# one body
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TidalBody:
    r"""One star -- mass, radius and retained :math:`\ell=2` modes -- in code units.

    Construct with :meth:`from_star` or :meth:`point_mass`. Frozen (and
    compared by identity: its arrays make value equality ambiguous).

    Attributes
    ----------
    name : str
    mass, radius : float
        :math:`M/M_\odot` and :math:`R/R_\odot`.
    n_pg : ndarray of int, shape (k,)
        Radial orders: ``<0`` g, ``0`` f, ``>0`` p.
    omega : ndarray, shape (k,)
        Angular eigenfrequencies, :math:`1/t_0`.
    norm, overlap : ndarray, shape (k,)
        :math:`N_n` and :math:`D_n` (dimensionless; pertde's ``norm`` and
        ``overlap``).
    xi_r_surface, xi_h_surface : ndarray, shape (k,)
        :math:`\xi_r` and :math:`\xi_h` at the outermost grid point
        (:math:`x\simeq1`), for the surface-displacement diagnostics.
    U_bind : float
        :math:`|U|` in units of :math:`GM^2/R` of this body; ``nan`` for a
        point mass with no structure.
    kind : str
        Which modes were retained: a family in :data:`MODE_KINDS`, or an explicit
        set of radial orders in the canonical form of :func:`mode_set`.
    star : pertde.star.Star or None
        The full model (profiles and eigenfunctions), for the density maps.
    units : CodeUnits or None
        The units the star was converted with; recorded in :meth:`spec`.
    coupling : ndarray, shape (k,)
        :math:`c_n\ge0` (derived).
    stiffness : ndarray, shape (k,)
        :math:`K_n=(8\pi/15)MR^2N_n` (derived).
    sign : ndarray, shape (k,)
        :math:`{\rm sgn}(D_n)` with :math:`{\rm sgn}(0)=+1` (derived).
    """

    name: str
    mass: float
    radius: float
    n_pg: np.ndarray
    omega: np.ndarray
    norm: np.ndarray
    overlap: np.ndarray
    xi_r_surface: np.ndarray
    xi_h_surface: np.ndarray
    U_bind: float
    kind: str
    star: Star | None = None
    units: CodeUnits | None = None

    coupling: np.ndarray = field(init=False, repr=False)
    stiffness: np.ndarray = field(init=False, repr=False)
    sign: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mass", float(self.mass))
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "U_bind", float(self.U_bind))
        for name in _MODE_ARRAYS:
            if np.ndim(getattr(self, name)) != 1:
                raise ValueError(f"TidalBody {self.name!r}: {name} must be 1D, "
                                 f"got shape {np.shape(getattr(self, name))}")
            if np.iscomplexobj(getattr(self, name)):
                raise ValueError(f"TidalBody {self.name!r}: {name} is complex; only real "
                                 "adiabatic modes are supported")
        n_pg = np.asarray(self.n_pg)
        if n_pg.size and not np.all(n_pg == np.rint(n_pg)):
            raise ValueError(f"TidalBody {self.name!r}: radial orders n_pg must be integers")
        object.__setattr__(self, "n_pg", _frozen(n_pg, dtype=int))
        for name in _MODE_ARRAYS[1:]:
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        self._check_structure()

        mass, radius, D, N = self.mass, self.radius, self.overlap, self.norm
        object.__setattr__(self, "stiffness",
                           _frozen((8 * np.pi / 15) * mass * radius**2 * N))
        object.__setattr__(self, "coupling",
                           _frozen(np.sqrt((32 * np.pi / 15) * mass * radius**2 * D**2 / N)))
        object.__setattr__(self, "sign", _frozen(np.where(D < 0, -1.0, 1.0)))
        self.check()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def from_star(cls, star: Star, units: CodeUnits = CodeUnits(),
                  kind="all") -> TidalBody:
        """Convert a :class:`pertde.star.Star` to code units, keeping a family or a mode set.

        Parameters
        ----------
        star
            A loaded model (see :func:`load_star`).
        units
            Supplies :math:`M_\\odot`, :math:`R_\\odot` and the frequency
            conversion; the default reproduces the original code's star data.
        kind
            ``"all"``, ``"g"``, ``"f"``, ``"p"``, or ``"none"`` (the original
            point-mass control: mass, radius and :math:`|U|` kept, no modes);
            or explicit radial orders, as a sequence (``[-1, 0, 1]``) or the
            canonical string :func:`mode_set` makes of it (``"n_pg:-1,0,1"``).
            Every listed order must exist in the model.

        Raises
        ------
        ValueError
            If ``kind`` selects no modes (``"g"`` for the fully convective
            0.15 Msun model). The original code silently returned a point mass.
        """
        if not isinstance(star, Star):
            raise TypeError(f"from_star needs a pertde.star.Star, got {type(star).__name__}")
        kind = normalize_kind(kind)
        idx = _mode_selection(star.n_pg, kind)
        if kind != "none" and idx.size == 0:
            raise ValueError(
                f"{star.name} has no {kind} modes; a body without modes is a point "
                "mass, so ask for it explicitly with kind='none'")
        return cls(
            name=star.name,
            mass=units.star_mass(star),
            radius=units.star_radius(star),
            n_pg=star.n_pg[idx],
            omega=units.gyre_omega_to_code(star, star.omega[idx]),
            norm=star.norm[idx],
            overlap=star.overlap[idx],
            xi_r_surface=star.xi_r[idx, -1],
            xi_h_surface=star.xi_h[idx, -1],
            U_bind=star.U_bind,
            kind=kind,
            star=star,
            units=units,
        )

    @classmethod
    def point_mass(cls, name: str, mass: float, radius: float,
                   U_bind: float = float("nan")) -> TidalBody:
        """A body with mass and radius (for contact) but no modes.

        ``U_bind`` defaults to ``nan``: a bare point mass has no binding energy.
        Use ``from_star(star, kind="none")`` to keep a real star's.
        """
        empty = np.zeros(0)
        return cls(name=name, mass=mass, radius=radius, n_pg=np.zeros(0, dtype=int),
                   omega=empty, norm=empty, overlap=empty, xi_r_surface=empty,
                   xi_h_surface=empty, U_bind=U_bind, kind="none")

    # ------------------------------------------------------------------
    # derived scalars
    # ------------------------------------------------------------------
    @property
    def n_modes(self) -> int:
        """Number of retained radial modes (each has five STF components)."""
        return int(self.omega.size)

    @property
    def is_point_mass(self) -> bool:
        """True when no modes are retained."""
        return self.n_modes == 0

    @property
    def deformability(self) -> float:
        r""":math:`\lambda=\sum_n c_n^2/(2\omega_n^2)`, in :math:`R_\odot^5/G`.

        The static response :math:`Q=-\lambda\mathcal E` of the retained modes.
        """
        return float(np.sum(self.coupling**2 / (2 * self.omega**2)))

    @property
    def k2(self) -> float:
        r"""Love number :math:`k_2=3\lambda/(2R^5)` (dimensionless, :math:`G=1`).

        Equals ``1.5 * pertde.response.love_number(star, kind=...)``. For a
        main-sequence star it is of order :math:`10^{-2}`
        (:math:`n=3` polytrope: 0.0144).
        """
        return 1.5 * self.deformability / self.radius**5

    @property
    def energy_scale(self) -> float:
        r""":math:`E_\star=GM^2/R` in code energy units: the star's own energy unit."""
        return self.mass**2 / self.radius

    @property
    def binding_energy(self) -> float:
        r""":math:`|U|\,GM^2/R` in code energy units (``nan`` if unknown)."""
        return self.U_bind * self.energy_scale

    @property
    def dynamical_time(self) -> float:
        r""":math:`t_\star=\sqrt{R^3/GM}` in code time units."""
        return math.sqrt(self.radius**3 / self.mass)

    # ------------------------------------------------------------------
    # modes
    # ------------------------------------------------------------------
    def mode_indices(self, kind: str = "all") -> np.ndarray:
        """Indices, into this body's modes, of family ``kind``."""
        return _mode_selection(self.n_pg, kind)

    def overlap_ratio(self) -> np.ndarray:
        r""":math:`D_n^2/N_n`, the normalisation-invariant coupling strength."""
        return self.overlap**2 / self.norm

    def displacement_amplitudes(self, u) -> np.ndarray:
        r"""Physical STF amplitudes :math:`q_n={\rm sgn}(D_n)\,u_n/\sqrt{K_n}`.

        Parameters
        ----------
        u : array_like, shape (k, 5) or (k, 5, N)
            This body's canonical coordinates.

        Returns
        -------
        ndarray, same shape
            Dimensionless; the displacement is
            :math:`R\sum_n[\xi_{r,n}(q_n:\hat s\hat s)\hat s
            +\xi_{h,n}\nabla_\Omega(q_n:\hat s\hat s)]`.
        """
        u = check_modes(u, self.n_modes, f"{self.name}.displacement_amplitudes")
        return u * per_row(self.sign / np.sqrt(self.stiffness), u.ndim)

    def canonical_coordinates(self, q) -> np.ndarray:
        r"""Inverse of :meth:`displacement_amplitudes`.

        :math:`u_n={\rm sgn}(D_n)\sqrt{K_n}\,q_n`, same shapes.
        """
        q = check_modes(q, self.n_modes, f"{self.name}.canonical_coordinates", "q")
        return q * per_row(self.sign * np.sqrt(self.stiffness), q.ndim)

    def quadrupole_components(self, u) -> np.ndarray:
        r"""This body's quadrupole :math:`Q_a=\sum_n c_nu_{n,a}`.

        Shape ``(5,)`` or ``(5, N)``, in :math:`M_\odot R_\odot^2`.
        """
        u = check_modes(u, self.n_modes, f"{self.name}.quadrupole_components")
        return np.tensordot(self.coupling, u, axes=(0, 0))

    def coupling_identity_error(self) -> float:
        r"""Relative violation of :math:`c_n\,{\rm sgn}(D_n)\sqrt{K_n}=\tfrac{16\pi}{15}MR^2D_n`.

        This is what makes :math:`\sum_nc_nu_n` the physical quadrupole of
        THEORY.md. Zero to rounding.
        """
        if self.n_modes == 0:
            return 0.0
        target = (16 * np.pi / 15) * self.mass * self.radius**2 * self.overlap
        got = self.coupling * self.sign * np.sqrt(self.stiffness)
        return float(np.max(np.abs(got - target)) / max(np.max(np.abs(target)), 1e-300))

    def rescaled(self, factors) -> TidalBody:
        r"""Copy with mode :math:`n`'s eigenfunction multiplied by ``factors[n]``.

        :math:`N\to a^2N`, :math:`D\to aD`, :math:`\xi\to a\xi`, and the attached
        star (if any) is rescaled to match. Only for asserting invariance:
        :attr:`coupling`, :attr:`deformability` and canonical trajectories must
        not change.

        Raises
        ------
        ValueError
            If ``factors`` is not ``(k,)``, finite and nonzero.
        """
        a = np.asarray(factors, dtype=float)
        if a.shape != (self.n_modes,) or not np.all(np.isfinite(a)) or np.any(a == 0):
            raise ValueError(
                f"rescaled: need {self.n_modes} finite nonzero factors, got shape {a.shape}")
        star = self.star
        if star is not None:
            full = np.ones(star.n_modes)
            for n, factor in zip(self.n_pg, a):
                full[np.flatnonzero(star.n_pg == n)] = factor
            star = star.rescaled(full)
        return replace(self, norm=self.norm * a**2, overlap=self.overlap * a,
                       xi_r_surface=self.xi_r_surface * a,
                       xi_h_surface=self.xi_h_surface * a, star=star)

    # ------------------------------------------------------------------
    # checks and reports
    # ------------------------------------------------------------------
    def check(self) -> None:
        """Raise ``ValueError`` listing every problem. Run at construction.

        Structure (shapes, finiteness, positivity, the mode family, :math:`|U|`)
        and then the free identity :meth:`coupling_identity_error`.
        """
        self._check_structure()
        error = self.coupling_identity_error()
        if error > 1e-12:
            raise ValueError(f"TidalBody {self.name!r}: coupling identity violated "
                             f"at {error:.2e}")

    def _check_structure(self) -> None:
        problems = []
        k = self.n_modes
        if not isinstance(self.name, str) or not self.name:
            problems.append("name must be a non-empty string")
        for name in ("mass", "radius"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                problems.append(f"{name} must be finite and positive, got {value!r}")
        try:
            normalize_kind(self.kind)
        except ValueError as exc:
            problems.append(f"kind {self.kind!r} is not valid: {exc}")
        for name in _MODE_ARRAYS:
            arr = getattr(self, name)
            if arr.shape != (k,):
                problems.append(f"{name} has shape {arr.shape}, expected ({k},)")
            elif not np.all(np.isfinite(arr)):
                problems.append(f"{name} is not finite")
        if problems:
            raise ValueError(f"TidalBody {self.name!r} is malformed:\n  - "
                             + "\n  - ".join(problems))

        if np.any(self.omega <= 0):
            problems.append("non-positive eigenfrequency")
        if np.any(self.norm <= 0):
            problems.append("non-positive mode norm")
        if len(np.unique(self.n_pg)) != k:
            problems.append("repeated radial order")
        try:
            family = self.n_pg[_mode_selection(self.n_pg, self.kind)]
        except ValueError as exc:
            problems.append(str(exc))
            family = self.n_pg
        if family.size != k:
            problems.append(f"modes {sorted(set(self.n_pg) - set(family))} are not "
                            f"in family {self.kind!r}")
        no_structure = self.star is None and k == 0
        if not (np.isfinite(self.U_bind) and self.U_bind > 0) and not (
                no_structure and np.isnan(self.U_bind)):
            problems.append(f"U_bind must be finite and positive (nan only for a bare "
                            f"point mass), got {self.U_bind!r}")
        if problems:
            raise ValueError(f"TidalBody {self.name!r} failed validation:\n  - "
                             + "\n  - ".join(problems))

    def summary(self) -> str:
        g, f, p = (len(self.mode_indices(kind)) for kind in ("g", "f", "p"))
        lines = [
            f"body          : {self.name}  [kind={self.kind}"
            f"{'' if self.star is not None else ', no stellar model'}]",
            f"M, R          : {self.mass:.6f} M_sun, {self.radius:.6f} R_sun",
            f"modes (l=2)   : {self.n_modes}  [g:{g} f:{f} p:{p}]",
            f"|U|, E_bind   : {self.U_bind:.6f} GM^2/R, {self.binding_energy:.6e} code",
            f"t_dyn         : {self.dynamical_time:.6f} t0",
        ]
        if self.n_modes:
            lines += [
                f"omega         : {self.omega.min():.6g} to {self.omega.max():.6g} /t0",
                f"lambda, k2    : {self.deformability:.6e} R_sun^5/G, {self.k2:.6e}",
            ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # record
    # ------------------------------------------------------------------
    def spec(self) -> dict:
        """JSON-able record: provenance plus the mode data actually used."""
        if self.star is not None:
            source = "star"
        elif self.n_modes == 0:
            source = "point_mass"
        else:
            source = "custom"
        out = {
            "name": self.name,
            "kind": self.kind,
            "source": source,
            "mass": self.mass,
            "radius": self.radius,
            "U_bind": None if np.isnan(self.U_bind) else self.U_bind,
        }
        for name in _MODE_ARRAYS:
            out[name] = getattr(self, name).tolist()
        if self.star is not None:
            out["star_dir"] = os.path.dirname(self.star.source_dir) or None
        if self.units is not None:
            out["constants"] = self.units.constants.as_dict()
        return out

    @classmethod
    def from_spec(cls, spec: dict, star_dir: str | None = None, *,
                  from_files: bool = True) -> TidalBody:
        """Rebuild a body from :meth:`spec`.

        Parameters
        ----------
        spec
            Output of :meth:`spec`.
        star_dir
            Parent directory of the models. Default: the recorded one if it
            exists, else :func:`default_star_dir`.
        from_files
            For a star-backed body, reload the model and verify it reproduces the
            recorded mode data. ``False`` rebuilds from the recorded numbers
            alone (no ``star``, so no density maps), which needs no files.

        Raises
        ------
        ValueError
            If the reloaded model differs from the record.
        """
        U_bind = float("nan") if spec.get("U_bind") is None else spec["U_bind"]
        units = CodeUnits(Constants(**spec["constants"])) if "constants" in spec else None
        source = spec.get("source")
        if source not in ("star", "point_mass", "custom"):
            raise ValueError(f"unknown body source {source!r} in spec")
        recorded = cls(name=spec["name"], mass=spec["mass"], radius=spec["radius"],
                       U_bind=U_bind, kind=spec["kind"], units=units,
                       **{name: np.asarray(spec[name]) for name in _MODE_ARRAYS})
        if source != "star" or not from_files:
            return recorded

        base = star_dir
        if base is None and spec.get("star_dir") and os.path.isdir(
                os.path.join(spec["star_dir"], spec["name"])):
            base = spec["star_dir"]
        body = cls.from_star(load_star(spec["name"], base), units or CodeUnits(), spec["kind"])
        differ = [name for name in ("mass", "radius", "U_bind") + _MODE_ARRAYS
                  if not _same(getattr(body, name), getattr(recorded, name))]
        if differ:
            raise ValueError(
                f"star files for {spec['name']!r} no longer reproduce the recorded "
                f"body (differ: {', '.join(differ)}); was it rescaled, built with other "
                "constants, or the model changed? Use from_files=False to rebuild "
                "from the record alone.")
        return body


def _each_state(fun, *arrays) -> np.ndarray:
    """Apply ``fun`` (one state ``(n, 5)`` -> ``(2, 5)``) to ``(n, 5)`` or ``(n, 5, N)`` arrays."""
    if arrays[0].ndim == 2:
        return fun(*arrays)
    return np.stack([fun(*(a[..., k] for a in arrays)) for k in range(arrays[0].shape[-1])], axis=-1)


def _same(a, b) -> bool:
    """Equal to the precision a reload on another machine could perturb."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    return bool(np.allclose(a, b, rtol=1e-12, atol=1e-12 * scale))


# ----------------------------------------------------------------------
# the binary
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Binary:
    r"""Two tidal bodies on a relative orbit :math:`\boldsymbol R=\boldsymbol z_1-\boldsymbol z_2`.

    Parameters
    ----------
    body1, body2 : TidalBody
    backreaction : bool
        ``True``: the full conservative problem. ``False``: the tidal term is
        dropped from the orbital equation only, so the orbit is a prescribed
        point-mass Kepler orbit (the pertde / test-particle limit); then
        :math:`H` is not conserved but :math:`E_{\rm orb}` is.

    Attributes (derived)
    --------------------
    masses, radii : ndarray, shape (2,)
    total_mass, mu, contact_radius : float
        :math:`M_1+M_2`, :math:`M_1M_2/(M_1+M_2)`, :math:`R_1+R_2`.
    deformabilities : ndarray, shape (2,)
        :math:`\lambda_A`.
    n_modes : int
        Radial modes over both bodies; body 1's come first.
    mode_counts : tuple[int, int]
    mode_slices : tuple[slice, slice]
        Rows of ``u``/``p`` belonging to each body.
    owner : ndarray of int, shape (n_modes,)
        0 or 1.
    omega, coupling, companion_mass : ndarray, shape (n_modes,)
        Per-mode :math:`\omega`, :math:`c`, and :math:`M_B` of the body that
        raises the tide on it.
    layout : StateLayout
    units : CodeUnits
        The units the bodies were converted with (the default for bodies built
        from numbers alone); both bodies must agree.
    """

    body1: TidalBody
    body2: TidalBody
    backreaction: bool = True
    nonlinear: tuple | None = None

    masses: np.ndarray = field(init=False, repr=False)
    radii: np.ndarray = field(init=False, repr=False)
    total_mass: float = field(init=False, repr=False)
    mu: float = field(init=False, repr=False)
    contact_radius: float = field(init=False, repr=False)
    deformabilities: np.ndarray = field(init=False, repr=False)
    n_modes: int = field(init=False, repr=False)
    mode_counts: tuple = field(init=False, repr=False)
    mode_slices: tuple = field(init=False, repr=False)
    owner: np.ndarray = field(init=False, repr=False)
    omega: np.ndarray = field(init=False, repr=False)
    coupling: np.ndarray = field(init=False, repr=False)
    companion_mass: np.ndarray = field(init=False, repr=False)
    layout: StateLayout = field(init=False, repr=False)
    units: CodeUnits = field(init=False, repr=False)
    model: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("body1", "body2"):
            if not isinstance(getattr(self, name), TidalBody):
                raise TypeError(f"Binary.{name} must be a TidalBody, "
                                f"got {type(getattr(self, name)).__name__}")
        if not isinstance(self.backreaction, (bool, np.bool_)):
            raise ValueError(f"backreaction must be a bool, got {self.backreaction!r}")
        object.__setattr__(self, "backreaction", bool(self.backreaction))

        bodies = self.bodies
        recorded = [b.units for b in bodies if b.units is not None]
        if len(recorded) == 2 and recorded[0].constants != recorded[1].constants:
            raise ValueError("the two bodies were converted with different constants")
        masses = np.array([b.mass for b in bodies])
        counts = tuple(b.n_modes for b in bodies)
        owner = np.repeat([0, 1], counts)
        derived = {
            "masses": _frozen(masses),
            "radii": _frozen([b.radius for b in bodies]),
            "total_mass": float(masses.sum()),
            "mu": float(np.prod(masses) / masses.sum()),
            "contact_radius": float(bodies[0].radius + bodies[1].radius),
            "deformabilities": _frozen([b.deformability for b in bodies]),
            "n_modes": int(sum(counts)),
            "mode_counts": counts,
            "mode_slices": (slice(0, counts[0]), slice(counts[0], counts[0] + counts[1])),
            "owner": _frozen(owner, dtype=int),
            "omega": _frozen(np.concatenate([b.omega for b in bodies])),
            "coupling": _frozen(np.concatenate([b.coupling for b in bodies])),
            "companion_mass": _frozen(masses[1 - owner]),
            "layout": StateLayout(int(sum(counts))),
            "units": recorded[0] if recorded else CodeUnits(),
        }
        for name, value in derived.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "model", self._nonlinear_model())

    def _nonlinear_model(self):
        """Check ``nonlinear`` (a pair of Couplings or None) and build the model, or None."""
        if self.nonlinear is None:
            return None
        from .couplings import Couplings
        from .nonlinear import NonlinearModel
        pair = tuple(self.nonlinear)
        if len(pair) != 2:
            raise ValueError(f"nonlinear must be a pair (one entry per body), got {len(pair)}")
        for body, c in zip(self.bodies, pair):
            if c is None:
                continue
            if not isinstance(c, Couplings):
                raise TypeError(f"nonlinear entries must be Couplings or None, got {type(c).__name__}")
            c.check(body)
        object.__setattr__(self, "nonlinear", pair)
        if all(c is None for c in pair):
            return None
        return NonlinearModel(self.mode_slices, pair)

    @property
    def bodies(self) -> tuple[TidalBody, TidalBody]:
        return (self.body1, self.body2)

    # ------------------------------------------------------------------
    # the two fields and the two quadrupoles
    # ------------------------------------------------------------------
    def quadrupole_components(self, u) -> np.ndarray:
        r""":math:`Q_{A,a}=\sum_{n\in A}c_{An}u_{An,a}+Q_{2,A,a}`.

        The quadratic term is present only when nonlinear couplings are attached.

        Parameters
        ----------
        u : array_like, shape (n_modes, 5) or (n_modes, 5, N)

        Returns
        -------
        ndarray, shape (2, 5) or (2, 5, N)
            In :math:`M_\odot R_\odot^2`.
        """
        u = check_modes(u, self.n_modes, "Binary.quadrupole_components")
        Q = np.stack([body.quadrupole_components(u[s])
                      for body, s in zip(self.bodies, self.mode_slices)])
        if self.model is not None:
            Q = Q + _each_state(self.model.quadrupole, u)
        return Q

    def quadrupole_rate(self, u, p) -> np.ndarray:
        r""":math:`\dot Q_A` at :math:`\dot u=p`: :math:`\sum c\,p` plus, with couplings,
        :math:`2\sum\beta_{nm}{\rm STF}(P_nU_m)`. Shapes as :meth:`quadrupole_components`."""
        u = check_modes(u, self.n_modes, "Binary.quadrupole_rate")
        p = check_modes(p, self.n_modes, "Binary.quadrupole_rate")
        Qdot = np.stack([body.quadrupole_components(p[s])
                         for body, s in zip(self.bodies, self.mode_slices)])
        if self.model is not None:
            Qdot = Qdot + _each_state(self.model.quadrupole_rate, u, p)
        return Qdot

    def _per_companion(self, unit_field: np.ndarray) -> np.ndarray:
        return per_row(self.masses[::-1], unit_field.ndim + 1) * unit_field

    def tidal_components(self, R) -> np.ndarray:
        r""":math:`\mathcal E_{A,a}=M_B f_a(\boldsymbol R)`: the field each body feels.

        Parameters
        ----------
        R : array_like, shape (3,) or (3, N)

        Returns
        -------
        ndarray, shape (2, 5) or (2, 5, N)
            Row ``A`` is the field on body ``A`` (raised by the other), in
            :math:`1/t_0^2`.
        """
        return self._per_companion(field_components(R))

    def tidal_rate(self, R, V) -> np.ndarray:
        r""":math:`\dot{\mathcal E}_{A,a}=M_B\dot f_a`, analytic; shape ``(2, 5[, N])``."""
        return self._per_companion(field_rate_components(R, V))

    # ------------------------------------------------------------------
    # checks, reports, record
    # ------------------------------------------------------------------
    def check(self) -> None:
        """Re-run both bodies' checks (raise ``ValueError`` on failure)."""
        for body in self.bodies:
            body.check()

    def summary(self) -> str:
        b1, b2 = self.bodies
        return "\n".join([
            f"binary        : {b1.name} [{b1.kind}] + {b2.name} [{b2.kind}]",
            f"masses        : {self.masses[0]:.6f}, {self.masses[1]:.6f} M_sun "
            f"(mu = {self.mu:.6f})",
            f"radii         : {self.radii[0]:.6f}, {self.radii[1]:.6f} R_sun "
            f"(contact at R = {self.contact_radius:.6f})",
            f"modes         : {self.mode_counts[0]} + {self.mode_counts[1]} radial "
            f"(state size {self.layout.size})",
            f"lambda        : {self.deformabilities[0]:.6e}, "
            f"{self.deformabilities[1]:.6e} R_sun^5/G",
            "backreaction  : "
            + ("on (conservative)" if self.backreaction else "OFF (prescribed orbit)"),
        ])

    def spec(self) -> dict:
        """JSON-able record of the binary, enough to rebuild it with :meth:`from_spec`.

        A binary with couplings is format ``Binary/3``: it records each body's
        coefficient content hash, not merely the stellar fingerprint, and
        :meth:`from_spec` needs those exact couplings back.
        """
        if self.nonlinear is None:
            return {"format": "bintides.Binary/1", "backreaction": self.backreaction,
                    "bodies": [body.spec() for body in self.bodies]}
        record = [None if c is None else
                  {"fingerprint": c.fingerprint, "n_pg": c.n_pg.tolist(), "quartic": c.has_quartic,
                   "content_hash": c.content_hash, "parts": sorted(c.parts), "provenance": c.provenance}
                  for c in self.nonlinear]
        return {"format": "bintides.Binary/3", "backreaction": self.backreaction,
                "bodies": [body.spec() for body in self.bodies], "nonlinear": record}

    @classmethod
    def from_spec(cls, spec: dict, star_dir: str | None = None, *,
                  from_files: bool = True, couplings=None) -> Binary:
        """Rebuild from :meth:`spec`; see :meth:`TidalBody.from_spec`."""
        if spec.get("format") not in ("bintides.Binary/1", "bintides.Binary/2", "bintides.Binary/3"):
            raise ValueError(f"not a bintides Binary spec (format={spec.get('format')!r})")
        bodies = [TidalBody.from_spec(b, star_dir, from_files=from_files)
                  for b in spec["bodies"]]
        if len(bodies) != 2:
            raise ValueError(f"a Binary spec has two bodies, got {len(bodies)}")
        if spec["format"] == "bintides.Binary/1" and couplings is None:
            return cls(bodies[0], bodies[1], backreaction=spec["backreaction"])
        recorded = spec.get("nonlinear") or [None, None]
        if couplings is None:
            raise ValueError("this binary was run with nonlinear couplings; pass them as couplings=")
        recorded, couplings = tuple(recorded), tuple(couplings)
        if len(recorded) != 2 or len(couplings) != 2:
            raise ValueError("nonlinear binary records and supplied couplings must each have two entries")
        if spec["format"] == "bintides.Binary/3":
            if any(rec is not None and "content_hash" not in rec for rec in recorded):
                raise ValueError("Binary/3 nonlinear record lacks required coefficient content hash")
        for rec, c in zip(recorded, couplings):
            mismatch = ((rec is None) != (c is None)
                        or (rec is not None and rec["fingerprint"] != c.fingerprint)
                        or (rec is not None and "content_hash" in rec and rec["content_hash"] != c.content_hash))
            if mismatch:
                raise ValueError("the couplings passed differ from the ones the binary was recorded with")
        return cls(bodies[0], bodies[1], backreaction=spec["backreaction"], nonlinear=tuple(couplings))

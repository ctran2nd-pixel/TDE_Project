r"""Inside a tidally deformed star: displacement, first-order density, surface.

Given one body's physical mode amplitudes :math:`q_n` (five STF components
each, from :meth:`TidalBody.displacement_amplitudes`), this module rebuilds the
linear displacement field from the stellar eigenfunctions of the attached
:class:`pertde.star.Star`, the first-order density it implies, and the deformed
surface. It holds the physics of the original ``visualization/density.py`` and the
surface formula of ``make_figures.mode_surface``; colour maps, images and video
belong to the scripts.

The displacement
----------------
With :math:`x=r/R_A` and a unit direction :math:`\hat{\boldsymbol s}`
(THEORY.md),

.. math::
   \frac{\boldsymbol\xi}{R_A} = (\hat s\!\cdot\!A\!\cdot\!\hat s)\,\hat s
   + 2\bigl[B\hat s-(\hat s\!\cdot\!B\!\cdot\!\hat s)\,\hat s\bigr],
   \qquad A(x)=\sum_n\xi_{r,n}(x)\,q_n,\quad B(x)=\sum_n\xi_{h,n}(x)\,q_n ,

because :math:`\nabla_\Omega(q:\hat s\hat s)=2[q\hat s-(q:\hat s\hat s)\hat s]`.
This angular formula is :func:`l2_displacement`, the one place it is written;
:func:`surface_contour`, :func:`displacement_field` and the surface diagnostics
of :mod:`bintides.diagnostics` all call it.

The density
-----------
For an :math:`\ell=2` field, :math:`\nabla_\Omega^2(q:\hat s\hat s)=-6\,q:\hat s\hat s`,
so the divergence is again an STF contraction,

.. math::
   \nabla\!\cdot\!\boldsymbol\xi = \Bigl(\xi_r'+\frac{2\xi_r}{x}-\frac{6\xi_h}{x}\Bigr)
   (q:\hat s\hat s) \equiv \hat s\!\cdot\!D(x)\!\cdot\!\hat s ,

and mass conservation of a fluid element gives the first-order Lagrangian density

.. math:: \rho_L(\boldsymbol r) = \rho_0(r)\,\bigl(1-\nabla\!\cdot\!\boldsymbol\xi\bigr),

carried to the Eulerian point :math:`\boldsymbol x=\boldsymbol r+\boldsymbol\xi(\boldsymbol r)`.
:func:`density_map` inverts that map by fixed-point iteration
:math:`\boldsymbol r\leftarrow\boldsymbol x-\boldsymbol\xi(\boldsymbol r)`, a
contraction while :math:`|\nabla\xi|<1`.

The surface bound
-----------------
The two terms of :math:`\boldsymbol\xi` are orthogonal, and the bracket is
twice the standard deviation of :math:`B`'s eigenvalues under the weights
:math:`\hat s_i^2`, so (audit 53)

.. math:: \max_{\hat s}\frac{|\boldsymbol\xi|}{R_A}\le
          \sqrt{\|A\|_{\rm op}^2+\bigl[\lambda_{\max}(B)-\lambda_{\min}(B)\bigr]^2},

rotation invariant and sharp (:math:`\sqrt{17}` for :math:`B={\rm diag}(-2,0,2)`).
That is :func:`surface_bound`.

Design notes
------------
* **Tabulate, then interpolate linearly.** The eigenfunctions are PCHIP
  interpolated once onto 4097 uniform radii (``np.unique`` first: GYRE repeats
  a radius at a composition interface) and every field point reads that table
  linearly -- an O(1) lookup, which is what makes a movie frame of
  :math:`10^5` pixels times five map iterations cheap. Scheme, grid and the
  clipping to :math:`x\le x_{\rm surface}` are the original renderer's, so its
  numbers are reproduced to rounding.
* **Three-dimensional.** The original renderer kept only the in-plane components and
  inverted the map inside the image plane. Here :math:`\boldsymbol\xi` is the
  full vector; the two agree for a tide raised in the plane (every orbit of the
  original examples) and differ at second order otherwise (:math:`1.2\times10^{-3}`
  in :math:`\max|\nabla\cdot\xi|` for the golden state, tilted out of plane).
* **Linear theory refuses to extrapolate.** :func:`density_map` raises, as the
  original renderer did, when :math:`1-\nabla\cdot\xi\le0` inside the star or the
  map inverse has not converged (:meth:`DensityMap.check`).
* **Units.** Positions and displacements in the body's radius :math:`R_A`;
  densities in :math:`M_\odot/R_\odot^3` (:meth:`DensityMap.rho_cgs` converts).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from .bodies import TidalBody
from .stf import to_tensor
from .types import check_modes
from .units import CodeUnits

#: Radial table size of the original renderer (and its default here).
N_RADIAL = 4097

#: Half-width of the original renderer's image, in stellar radii.
EXTENT_DEFAULT = 1.16

#: The original renderer's limit on the map-inverse residual, in stellar radii.
INVERSE_TOLERANCE = 2e-4


# ----------------------------------------------------------------------
# the angular formulae: the one place each is written
# ----------------------------------------------------------------------
def l2_displacement(radial, horizontal, n_hat) -> np.ndarray:
    r""":math:`(\hat s\cdot A\cdot\hat s)\hat s+2[B\hat s-(\hat s\cdot B\cdot\hat s)\hat s]`.

    Parameters
    ----------
    radial, horizontal : array_like, shape (3, 3, ...)
        :math:`A` and :math:`B`, the mode sums weighted by :math:`\xi_r` and
        :math:`\xi_h` at the radius of interest.
    n_hat : array_like, shape (3, ...)
        Unit directions. The trailing axes of all three broadcast together.

    Returns
    -------
    ndarray, shape (3, ...)
        :math:`\boldsymbol\xi/R_A`.
    """
    A = np.asarray(radial, dtype=float)
    B = np.asarray(horizontal, dtype=float)
    s = np.asarray(n_hat, dtype=float)
    if A.shape[:2] != (3, 3) or B.shape[:2] != (3, 3) or s.shape[:1] != (3,):
        raise ValueError(f"l2_displacement: expected (3,3,...), (3,3,...), (3,...); got "
                         f"{A.shape}, {B.shape}, {s.shape}")
    As = np.einsum("ij...,j...->i...", A, s)
    Bs = np.einsum("ij...,j...->i...", B, s)
    sAs = np.einsum("i...,i...->...", s, As)
    sBs = np.einsum("i...,i...->...", s, Bs)
    return sAs * s + 2.0 * (Bs - sBs * s)


def surface_bound(radial, horizontal) -> np.ndarray:
    r"""Rigorous all-direction bound on :math:`|\boldsymbol\xi|/R_A` (module docstring).

    Parameters
    ----------
    radial, horizontal : array_like, shape (3, 3, ...)
        Symmetric surface tensors (:func:`surface_tensors`).

    Returns
    -------
    ndarray, shape (...)
        :math:`\sqrt{\|A\|_{\rm op}^2+[\lambda_{\max}(B)-\lambda_{\min}(B)]^2}`.
    """
    A = np.moveaxis(np.asarray(radial, dtype=float), (0, 1), (-2, -1))
    B = np.moveaxis(np.asarray(horizontal, dtype=float), (0, 1), (-2, -1))
    a = np.linalg.eigvalsh(A)
    b = np.linalg.eigvalsh(B)
    radial_norm = np.max(np.abs(a), axis=-1)
    return np.sqrt(radial_norm**2 + (b[..., -1] - b[..., 0]) ** 2)


# ----------------------------------------------------------------------
# the surface (needs only the surface eigenfunction values)
# ----------------------------------------------------------------------
def surface_tensors(body: TidalBody, q) -> tuple[np.ndarray, np.ndarray]:
    r"""Surface tensors :math:`S^r=\sum_n\xi_{r,n}(1)q_n`, :math:`S^h=\sum_n\xi_{h,n}(1)q_n`.

    Parameters
    ----------
    body
        Supplies :attr:`TidalBody.xi_r_surface`, :attr:`TidalBody.xi_h_surface`
        (no stellar model needed, so this works for a body rebuilt from a
        record).
    q : array_like, shape (k, 5) or (k, 5, N)
        Physical STF amplitudes of this body's modes.

    Returns
    -------
    S_r, S_h : ndarray, shape (3, 3) or (3, 3, N)
    """
    q = check_modes(q, body.n_modes, f"{body.name} surface_tensors", "q")
    radial = np.tensordot(body.xi_r_surface, q, axes=(0, 0))
    horizontal = np.tensordot(body.xi_h_surface, q, axes=(0, 0))
    return to_tensor(radial, axis=0), to_tensor(horizontal, axis=0)


def _circle(samples: int, radius: float = 1.0) -> np.ndarray:
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError(f"samples must be an integer >= 2, got {samples!r}")
    phi = np.linspace(0.0, 2.0 * np.pi, samples)
    return radius * np.stack([np.cos(phi), np.sin(phi), np.zeros(samples)])


def surface_contour(body: TidalBody, q, samples: int = 181) -> np.ndarray:
    r"""The deformed surface in the equatorial plane: :math:`\hat s+\boldsymbol\xi(R_A\hat s)/R_A`.

    The single place the plotted surface comes from (the original
    ``make_figures.mode_surface``, which drew no visual amplification).

    Parameters
    ----------
    body
        The deformed body.
    q : array_like, shape (k, 5)
        Its physical STF amplitudes at one time.
    samples
        Points on the closed curve; :math:`\phi` runs over :math:`[0, 2\pi]`
        inclusive, so the first and last coincide.

    Returns
    -------
    ndarray, shape (3, samples)
        Points in units of :math:`R_A`, relative to the body's centre. The
        :math:`z` component is the out-of-plane displacement of the
        equatorial ring (zero for a tide raised in the plane). Multiply by
        ``body.radius`` for :math:`R_\odot`.
    """
    q = check_modes(q, body.n_modes, f"{body.name} surface_contour (one time)", "q", tail=())
    s = _circle(samples)
    S_r, S_h = surface_tensors(body, q)
    return s + l2_displacement(S_r[..., None], S_h[..., None], s)


# ----------------------------------------------------------------------
# the interior: radial tables
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class RadialProfiles:
    r"""One body's eigenfunctions and density tabulated on a uniform radial grid.

    Built by :func:`radial_profiles`; all field functions read it.

    Attributes
    ----------
    name : str
    n_pg : ndarray of int, shape (k,)
        The body's modes, in its order.
    x : ndarray, shape (m,)
        :math:`r/R_A`, uniform on :math:`[0,1]`.
    xi_r, xi_h : ndarray, shape (k, m)
        Eigenfunctions, evaluated at :math:`\min(x, x_{\rm surface})`.
    divergence : ndarray, shape (k, m)
        :math:`\xi_r'+2\xi_r/x-6\xi_h/x`, set to 0 at :math:`x=0`.
    log_rho : ndarray, shape (m,)
        :math:`\ln\rho_0` with :math:`\rho_0` in code units
        (:math:`M_\odot/R_\odot^3`).
    x_surface : float
        Outermost point of the model grid (slightly below 1); beyond it the
        tables hold the surface values.
    radius : float
        :math:`R_A` in :math:`R_\odot`.
    """

    name: str
    n_pg: np.ndarray
    x: np.ndarray
    xi_r: np.ndarray
    xi_h: np.ndarray
    divergence: np.ndarray
    log_rho: np.ndarray
    x_surface: float
    radius: float
    n_modes: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        m = self.x.size
        for name in ("xi_r", "xi_h", "divergence"):
            if getattr(self, name).shape != (self.n_pg.size, m):
                raise ValueError(f"RadialProfiles.{name} has shape "
                                 f"{getattr(self, name).shape}, expected ({self.n_pg.size}, {m})")
        if self.log_rho.shape != (m,):
            raise ValueError(f"RadialProfiles.log_rho has shape {self.log_rho.shape}")
        object.__setattr__(self, "n_modes", int(self.n_pg.size))

    def sample(self, table, r) -> np.ndarray:
        r"""Linear interpolation of ``table`` (shape ``(c, m)``) at radii ``r``.

        ``r`` is clipped to :math:`[0,1]`. Returns shape ``(c,) + r.shape``.
        """
        table = np.asarray(table, dtype=float)
        r = np.asarray(r, dtype=float)
        m = self.x.size
        index = np.clip(r, 0.0, 1.0) * (m - 1)
        lower = np.minimum(index.astype(np.intp), m - 2)
        frac = index - lower
        return table[:, lower] * (1.0 - frac) + table[:, lower + 1] * frac

    def summary(self) -> str:
        return "\n".join([
            f"profiles      : {self.name}, {self.n_modes} modes",
            f"radial grid   : {self.x.size} points, x_surface = {self.x_surface:.8f}",
            f"rho_0         : {np.exp(self.log_rho[0]):.6e} (centre) M_sun/R_sun^3",
        ])


def radial_profiles(body: TidalBody, n_points: int = N_RADIAL) -> RadialProfiles:
    r"""Tabulate ``body``'s eigenfunctions, divergence factor and density.

    Parameters
    ----------
    body
        Must carry its :class:`pertde.star.Star` (``from_star``, or
        ``from_spec(..., from_files=True)``): the interior needs the full
        eigenfunctions, not just their surface values.
    n_points
        Size of the uniform radial table.

    Raises
    ------
    ValueError
        If the body has no stellar model, or a mode of the body is missing from
        it.
    """
    star = body.star
    if star is None:
        raise ValueError(f"{body.name}: no stellar model attached; the interior field "
                         "needs one (build the body with TidalBody.from_star)")
    if not isinstance(n_points, (int, np.integer)) or n_points < 2:
        raise ValueError(f"n_points must be an integer >= 2, got {n_points!r}")
    rows = []
    for n in body.n_pg:
        hit = np.flatnonzero(star.n_pg == n)
        if hit.size != 1:
            raise ValueError(f"{body.name}: mode n_pg={int(n)} not found once in the star")
        rows.append(int(hit[0]))
    rows = np.asarray(rows, dtype=int)

    x_model, first = np.unique(star.x, return_index=True)
    grid = np.linspace(0.0, 1.0, int(n_points))
    at = np.minimum(grid, x_model[-1])
    k = rows.size
    if k:
        xi_r_interp = PchipInterpolator(x_model, star.xi_r[rows][:, first], axis=1)
        xi_h_interp = PchipInterpolator(x_model, star.xi_h[rows][:, first], axis=1)
        xi_r = xi_r_interp(at)
        xi_h = xi_h_interp(at)
        divergence = (xi_r_interp.derivative()(at)
                      + (2.0 * xi_r - 6.0 * xi_h) / np.maximum(at, 1e-12))
        divergence[:, 0] = 0.0
    else:
        xi_r = xi_h = divergence = np.zeros((0, grid.size))
    units = body.units or CodeUnits()
    rho = units.stellar_to_code(np.maximum(star.rho[first], 0.0), "density", star)
    log_rho = PchipInterpolator(x_model, np.log(np.maximum(rho, 1e-300)))(at)
    return RadialProfiles(name=body.name, n_pg=np.array(body.n_pg), x=grid,
                          xi_r=xi_r, xi_h=xi_h, divergence=divergence,
                          log_rho=log_rho, x_surface=float(x_model[-1]),
                          radius=body.radius)


def _as_profiles(body_or_profiles) -> RadialProfiles:
    if isinstance(body_or_profiles, RadialProfiles):
        return body_or_profiles
    if isinstance(body_or_profiles, TidalBody):
        return radial_profiles(body_or_profiles)
    raise TypeError(f"expected a TidalBody or RadialProfiles, got "
                    f"{type(body_or_profiles).__name__}")


def profile_tensors(body_or_profiles, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Mode sums :math:`A(x)`, :math:`B(x)`, :math:`D(x)` on the radial table.

    Parameters
    ----------
    body_or_profiles : TidalBody or RadialProfiles
    q : array_like, shape (k, 5)
        Physical STF amplitudes at one time.

    Returns
    -------
    A, B, D : ndarray, shape (3, 3, m)
        Weighted by :math:`\xi_r`, :math:`\xi_h` and the divergence factor.
    """
    profiles = _as_profiles(body_or_profiles)
    q = check_modes(q, profiles.n_modes, profiles.name, "q", tail=())
    return tuple(to_tensor(table.T @ q, axis=1).transpose(1, 2, 0)
                 for table in (profiles.xi_r, profiles.xi_h, profiles.divergence))


def _tables(profiles: RadialProfiles, q) -> np.ndarray:
    """``(15, m)``: the five components of A, B and D stacked, for one lookup."""
    q = check_modes(q, profiles.n_modes, profiles.name, "q", tail=())
    return np.concatenate([q.T @ profiles.xi_r, q.T @ profiles.xi_h,
                           q.T @ profiles.divergence])


def _points(points, what: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(points, dtype=float)
    if X.ndim < 1 or X.shape[0] != 3:
        raise ValueError(f"{what}: points must have shape (3, ...), got {X.shape}")
    r = np.sqrt(np.sum(X * X, axis=0))
    return X, r, X / np.maximum(r, 1e-14)


def _fields(profiles: RadialProfiles, tables: np.ndarray, X: np.ndarray):
    """Displacement (3, ...) and divergence (...) at material points ``X``."""
    _, r, s = _points(X, "field")
    sampled = profiles.sample(tables, r)
    A, B, D = (to_tensor(sampled[i:i + 5], axis=0) for i in (0, 5, 10))
    xi = l2_displacement(A, B, s)
    div = np.einsum("i...,ij...,j...->...", s, D, s)
    return xi, div, r


def displacement_field(body_or_profiles, q, points) -> np.ndarray:
    r""":math:`\boldsymbol\xi/R_A` at material points.

    Parameters
    ----------
    body_or_profiles : TidalBody or RadialProfiles
    q : array_like, shape (k, 5)
    points : array_like, shape (3, ...)
        Unperturbed positions :math:`\boldsymbol r/R_A` in the body frame.
        Beyond the model surface the surface value is used (as the original
        renderer did); such points lie outside the star.

    Returns
    -------
    ndarray, shape (3, ...)
    """
    profiles = _as_profiles(body_or_profiles)
    X, _, _ = _points(points, "displacement_field")
    return _fields(profiles, _tables(profiles, q), X)[0]


def divergence_field(body_or_profiles, q, points) -> np.ndarray:
    r""":math:`\nabla\cdot\boldsymbol\xi` (dimensionless) at material points, shape ``(...)``."""
    profiles = _as_profiles(body_or_profiles)
    X, _, _ = _points(points, "divergence_field")
    return _fields(profiles, _tables(profiles, q), X)[1]


def lagrangian_density(body_or_profiles, q, points) -> np.ndarray:
    r""":math:`\rho_L=\rho_0(r)(1-\nabla\cdot\boldsymbol\xi)` at material points.

    In code units (:math:`M_\odot/R_\odot^3`), shape ``(...)``; zero outside
    the model surface.
    """
    profiles = _as_profiles(body_or_profiles)
    X, r, _ = _points(points, "lagrangian_density")
    div = _fields(profiles, _tables(profiles, q), X)[1]
    rho0 = np.exp(profiles.sample(profiles.log_rho[None], r)[0])
    return np.where(r <= profiles.x_surface, rho0 * (1.0 - div), 0.0)


def material_contour(body_or_profiles, q, radius: float = 1.0,
                     samples: int = 240) -> np.ndarray:
    r"""The deformed image :math:`\boldsymbol r+\boldsymbol\xi(\boldsymbol r)` of an equatorial circle.

    The circle is :math:`|\boldsymbol r|=` ``radius`` (material radius, units of
    :math:`R_A`) in the :math:`xy` plane.

    Returns shape ``(3, samples)`` in units of :math:`R_A` (the original renderer's
    ``contour``). At ``radius=1`` it equals :func:`surface_contour`.
    """
    profiles = _as_profiles(body_or_profiles)
    if not (np.isfinite(radius) and radius >= 0):
        raise ValueError(f"radius must be finite and non-negative, got {radius!r}")
    r = _circle(samples, float(radius))
    return r + displacement_field(profiles, q, r)


# ----------------------------------------------------------------------
# the Eulerian density map
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class DensityMap:
    r"""First-order density at Eulerian points :math:`\boldsymbol x=\boldsymbol r+\boldsymbol\xi`.

    Attributes
    ----------
    points : ndarray, shape (3, ...)
        The Eulerian points :math:`\boldsymbol x/R_A` asked for.
    material : ndarray, shape (3, ...)
        Their material (unperturbed) positions :math:`\boldsymbol r/R_A`.
    valid : ndarray of bool, shape (...)
        ``True`` where :math:`|\boldsymbol r|\le x_{\rm surface}`: inside the star.
    divergence : ndarray, shape (...)
        :math:`\nabla\cdot\boldsymbol\xi` at the material point.
    density_factor : ndarray, shape (...)
        :math:`1-\nabla\cdot\boldsymbol\xi`.
    rho : ndarray, shape (...)
        :math:`\rho_L`, code units; 0 outside the star.
    residual : ndarray, shape (...)
        :math:`|\boldsymbol r+\boldsymbol\xi(\boldsymbol r)-\boldsymbol x|/R_A` after the
        last iteration.
    max_divergence, minimum_density_factor, max_inverse_residual : float
        Over valid points (0, 1, 0 if there are none) -- the original renderer's
        three checks.
    """

    points: np.ndarray
    material: np.ndarray
    valid: np.ndarray
    divergence: np.ndarray
    density_factor: np.ndarray
    rho: np.ndarray
    residual: np.ndarray
    max_divergence: float = field(init=False)
    minimum_density_factor: float = field(init=False)
    max_inverse_residual: float = field(init=False)

    def __post_init__(self) -> None:
        v = self.valid
        any_valid = bool(np.any(v))
        object.__setattr__(self, "max_divergence",
                           float(np.max(np.abs(self.divergence[v]))) if any_valid else 0.0)
        object.__setattr__(self, "minimum_density_factor",
                           float(np.min(self.density_factor[v])) if any_valid else 1.0)
        object.__setattr__(self, "max_inverse_residual",
                           float(np.max(self.residual[v])) if any_valid else 0.0)

    def check(self, tolerance: float = INVERSE_TOLERANCE) -> None:
        """Raise ``ValueError`` if linear theory or the map inverse failed.

        Messages are the original renderer's.
        """
        if self.minimum_density_factor <= 0:
            raise ValueError(
                "Linear material density became nonpositive "
                f"(min 1 - div xi = {self.minimum_density_factor:.3g}): the mode "
                "amplitude is outside linear theory")
        if self.max_inverse_residual > tolerance:
            raise ValueError(
                "Material-map inverse is insufficiently converged "
                f"(residual {self.max_inverse_residual:.3g} R > {tolerance:.3g} R)")

    def rho_cgs(self, units: CodeUnits | None = None) -> np.ndarray:
        """:attr:`rho` in g/cm^3, through :meth:`CodeUnits.to_cgs`."""
        return (units or CodeUnits()).to_cgs(self.rho, "density")

    def summary(self) -> str:
        return "\n".join([
            f"points        : {self.valid.size} ({int(np.sum(self.valid))} inside the star)",
            f"max |div xi|  : {self.max_divergence:.6g}",
            f"min 1-div xi  : {self.minimum_density_factor:.6g}",
            f"map residual  : {self.max_inverse_residual:.3g} R",
        ])


def density_map(body_or_profiles, q, points, iterations: int = 5,
                check: bool = True) -> DensityMap:
    r"""First-order density at Eulerian points, inverting the material map.

    Parameters
    ----------
    body_or_profiles : TidalBody or RadialProfiles
    q : array_like, shape (k, 5)
        Physical STF amplitudes at one time.
    points : array_like, shape (3, ...)
        Eulerian points :math:`\boldsymbol x/R_A` (e.g. :func:`equatorial_grid`).
    iterations
        Fixed-point iterations
        :math:`\boldsymbol r\leftarrow\boldsymbol x-\boldsymbol\xi(\boldsymbol r)`
        (5, as the original renderer; each gains a factor :math:`|\nabla\xi|`).
    check
        Run :meth:`DensityMap.check` before returning.

    Raises
    ------
    ValueError
        With ``check``: non-positive first-order density inside the star, or an
        unconverged inverse.
    """
    profiles = _as_profiles(body_or_profiles)
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations!r}")
    X, _, _ = _points(points, "density_map")
    tables = _tables(profiles, q)
    r_pts = X.copy()
    for _ in range(int(iterations)):
        r_pts = X - _fields(profiles, tables, r_pts)[0]
    xi, div, r = _fields(profiles, tables, r_pts)
    valid = r <= profiles.x_surface
    factor = 1.0 - div
    rho0 = np.exp(profiles.sample(profiles.log_rho[None], r)[0])
    out = DensityMap(points=X, material=r_pts, valid=valid, divergence=div,
                     density_factor=factor, rho=np.where(valid, rho0 * factor, 0.0),
                     residual=np.sqrt(np.sum((r_pts + xi - X) ** 2, axis=0)))
    if check:
        out.check()
    return out


def equatorial_grid(size: int, extent: float = EXTENT_DEFAULT) -> np.ndarray:
    r"""Pixel centres of a ``size`` x ``size`` image of the equatorial plane.

    Rows run from :math:`y=+{\rm extent}` (top) down, columns from
    :math:`x=-{\rm extent}`, as in the original renderer. Returns shape
    ``(3, size, size)`` in units of :math:`R_A` (:math:`z=0`).
    """
    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    if not (np.isfinite(extent) and extent > 0):
        raise ValueError(f"extent must be finite and positive, got {extent!r}")
    coords = (np.arange(size, dtype=float) + 0.5) / size * (2.0 * extent) - extent
    xx, yy = np.meshgrid(coords, -coords)
    return np.stack([xx, yy, np.zeros_like(xx)])

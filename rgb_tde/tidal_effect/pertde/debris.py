r"""Stage two: freeze the star, free-stream the debris, get the fallback rate.

Stage one described the star as a coherent object whose modes are driven by the
tide. That description is valid up to the moment self-gravity loses and useless
afterwards. Stage two takes the deformed star at :math:`\tau_{\rm TDE}`, discards
pressure and self-gravity, and lets every fluid element follow its own geodesic.

What is fixed here relative to the published implementation
-----------------------------------------------------------
* **Seeded.** The sampler takes an explicit ``seed``/``rng``. The published one
  draws from numpy's global legacy generator with no seed argument, so its
  figures are not reproducible and any comparison against it is flaky.
* **Repeatable.** Nothing mutates the objects it is given, so a star can be
  sampled as many times as a convergence study needs.
* **One normalisation, documented per field.** The published
  ``rel_whole_star_sample`` returns ``dEnergy_random`` divided by
  :math:`\Delta\varepsilon` while ``dLz_random`` and ``dQ_random`` are raw;
  feeding them to the period calculator without multiplying the energy back
  shifts fallback times by :math:`\Delta\varepsilon^{3/2}\sim10^{-5}` and
  produces a perfectly smooth, entirely wrong curve. Here every array is stored
  **unnormalised**, in black hole units, and normalised quantities are
  properties with the scale in their name.
* **Fates are explicit.** Elements are labelled bound, unbound or captured,
  rather than appearing as unexplained ``NaN``.

The frozen-in energy spread
---------------------------
A fluid element at :math:`\mathbf X+\mathbf x` has specific orbital energy

.. math:: \varepsilon \simeq \frac{GM_{\rm BH}}{R_{\rm TDE}^2}\,x_\parallel ,

odd in :math:`x_\parallel`, so a symmetric star sends exactly half its mass out
and keeps half. The scale is :math:`\Delta\varepsilon = GM_{\rm BH}R_\star/R_p^2`
(Rees), and this model improves on that estimate in two ways: the expansion
point is :math:`R_{\rm TDE}`, not :math:`R_p`, and :math:`\mathbf x` includes the
tidal deformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .star import Star
from .units import UnitSystem


class Fate(IntEnum):
    """What becomes of a fluid element. Stored per element, never implicit."""

    BOUND = 0        #: returns after a finite radial period
    UNBOUND = 1      #: :math:`E+\delta E \ge 1`, escapes
    CAPTURED = 2     #: no turning point outside the horizon; swallowed


@dataclass(frozen=True)
class DebrisCloud:
    r"""A Monte-Carlo cloud of equal-mass fluid elements at disruption.

    All quantities are in **black hole units** and **unnormalised**. Normalised
    views are properties whose names carry the scale.

    Attributes
    ----------
    r_star_units : ndarray, shape (n,)
        Unperturbed radius of each element, in :math:`R_\star`.
    n_hat : ndarray, shape (3, n)
        Unperturbed direction in the star's local frame.
    xi : ndarray, shape (3, n)
        Tidal displacement, in :math:`R_\star`.
    position : ndarray, shape (3, n)
        Perturbed position relative to the stellar centre, in the local frame
        and in :math:`R_\star`.
    dE, dLz, dQ : ndarray, shape (n,)
        Perturbations to the constants of motion. ``dLz`` and ``dQ`` are zero
        for the Newtonian backend, which needs only the energy.
    dE_rigid : ndarray, shape (n,)
        The same energy perturbation computed with ``xi = 0``. The difference
        between this and ``dE`` is the entire effect of dynamical tides on the
        light curve.
    fallback_time : ndarray, shape (n,)
        Return time in :math:`GM_{\rm BH}/c^3`; ``nan`` unless bound.
    fate : ndarray of Fate, shape (n,)
    mass_fraction : float
        Mass carried by one element, :math:`1/n` by construction.
    """

    r_star_units: np.ndarray
    n_hat: np.ndarray
    xi: np.ndarray
    position: np.ndarray
    dE: np.ndarray
    dLz: np.ndarray
    dQ: np.ndarray
    dE_rigid: np.ndarray
    fallback_time: np.ndarray
    fate: np.ndarray
    mass_fraction: float
    delta_epsilon: float
    R_tde: float
    Rp: float
    seed: int | None

    # ------------------------------------------------------------------
    # normalised views
    # ------------------------------------------------------------------
    @property
    def energy_over_delta_eps(self) -> np.ndarray:
        r""":math:`\delta E/\Delta\varepsilon`, the usual plotting variable."""
        return self.dE / self.delta_epsilon

    @property
    def energy_rigid_over_delta_eps(self) -> np.ndarray:
        return self.dE_rigid / self.delta_epsilon

    @property
    def bound_fraction(self) -> float:
        """Fraction of stellar mass that returns.

        Exactly 0.5 for a Newtonian encounter with a symmetric star. **Below**
        0.5 in Kerr, because some debris is captured -- an effect with no
        Newtonian counterpart, and the reason this is reported separately from
        the unbound fraction.
        """
        return float(np.mean(self.fate == Fate.BOUND))

    @property
    def unbound_fraction(self) -> float:
        return float(np.mean(self.fate == Fate.UNBOUND))

    @property
    def captured_fraction(self) -> float:
        return float(np.mean(self.fate == Fate.CAPTURED))

    # ------------------------------------------------------------------
    # distributions
    # ------------------------------------------------------------------
    def dMdE(self, bins: int = 100, span: tuple[float, float] = (-3.0, 3.0),
             rigid: bool = False) -> tuple[np.ndarray, np.ndarray]:
        r"""Return ``(centres, dM/d(eps/Delta_eps))`` normalised to unit total mass."""
        e = self.energy_rigid_over_delta_eps if rigid else self.energy_over_delta_eps
        hist, edges = np.histogram(e, bins=bins, range=span, density=True)
        return 0.5 * (edges[1:] + edges[:-1]), hist

    def dMdT(self, bins: int = 80,
             span: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        r"""Return ``(T, dM/dT)`` on a logarithmic grid, in black hole units.

        Normalised to the **total** stellar mass, so the integral gives the
        returning fraction rather than one. That is the convention of the
        published papers, and it makes "how much mass actually comes back"
        readable straight off the plot.
        """
        T = self.fallback_time[self.fate == Fate.BOUND]
        if T.size == 0:
            return np.array([]), np.array([])
        if span is None:
            span = (np.percentile(T, 0.5), np.percentile(T, 99.5))
        edges = np.logspace(np.log10(span[0]), np.log10(span[1]), bins + 1)
        counts, _ = np.histogram(T, bins=edges)
        centres = np.sqrt(edges[1:] * edges[:-1])
        return centres, counts * self.mass_fraction / np.diff(edges)

    def summary(self) -> str:
        return "\n".join([
            f"elements      : {len(self.dE):,}  (seed {self.seed})",
            f"bound         : {self.bound_fraction:.4f}",
            f"unbound       : {self.unbound_fraction:.4f}",
            f"captured      : {self.captured_fraction:.4f}",
            f"Delta_eps     : {self.delta_epsilon:.6e}",
            f"rms eps/D_eps : {np.sqrt(np.mean(self.energy_over_delta_eps**2)):.4f}",
        ])


# ----------------------------------------------------------------------
# the displacement field
# ----------------------------------------------------------------------
def _angular_basis(n_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Return :math:`\partial_\theta\hat n` and :math:`\partial_\phi\hat n`.

    The floor on :math:`\sin\theta` guards the poles. Sampling one exactly has
    probability zero, but "probability zero" and "never" differ once a scan runs
    a thousand times.
    """
    sin_theta = np.sqrt(np.maximum(1.0 - n_hat[2] ** 2, 1e-300))
    dn_dtheta = np.vstack((n_hat[0] * n_hat[2] / sin_theta,
                           n_hat[1] * n_hat[2] / sin_theta,
                           -sin_theta))
    dn_dphi = np.vstack((-n_hat[1], n_hat[0], np.zeros_like(n_hat[0])))
    return dn_dtheta, dn_dphi


def displacement_field(star: Star, q_tde: np.ndarray, r: np.ndarray,
                       n_hat: np.ndarray) -> np.ndarray:
    r"""Reconstruct :math:`\boldsymbol\xi(r,\hat n)` from the mode amplitudes.

    The mode sum is collapsed onto the radial grid,
    :math:`\xi_r^{ij}(r)=\sum_n q^{(n)}_{ij}\xi_r^{(n)}(r)`, then contracted with
    the :math:`\ell=2` angular structure

    .. math::
       \xi^i = \hat n^i\hat n^j\hat n^k\,\xi_r^{jk}
       + 2(\partial_\theta\hat n)^i \hat n^j (\partial_\theta\hat n)^k\,\xi_h^{jk}
       + \frac{2(\partial_\phi\hat n)^i \hat n^j (\partial_\phi\hat n)^k}
              {\sin^2\theta}\,\xi_h^{jk} .

    Returns
    -------
    xi : ndarray, shape (3, n)
        In units of :math:`R_\star`, in the star's local frame.
    """
    xi_r_t = np.einsum("nab,nk->abk", q_tde, star.xi_r)
    xi_h_t = np.einsum("nab,nk->abk", q_tde, star.xi_h)

    xi_r_at = np.empty((3, 3, len(r)))
    xi_h_at = np.empty((3, 3, len(r)))
    for a in range(3):
        for b in range(3):
            xi_r_at[a, b] = np.interp(r, star.x, xi_r_t[a, b])
            xi_h_at[a, b] = np.interp(r, star.x, xi_h_t[a, b])

    dn_dtheta, dn_dphi = _angular_basis(n_hat)
    inv_sin2 = 1.0 / np.maximum(1.0 - n_hat[2] ** 2, 1e-300)

    return (np.einsum("ip,jp,kp,jkp->ip", n_hat, n_hat, n_hat, xi_r_at)
            + 2.0 * np.einsum("ip,jp,kp,jkp->ip", dn_dtheta, n_hat, dn_dtheta, xi_h_at)
            + 2.0 * np.einsum("ip,jp,kp,jkp,p->ip", dn_dphi, n_hat, dn_dphi,
                              xi_h_at, inv_sin2))


def sample_star(star: Star, q_tde: np.ndarray, n_particles: int = 200_000,
                seed: int | None = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Draw equal-mass fluid elements from the deformed star.

    Radii come from the inverse cumulative mass distribution and directions are
    isotropic, so every element carries the same mass and the histogram weights
    are uniform. The published code instead uses a deterministic radial grid
    crossed with random directions and carries explicit :math:`\dd m` weights;
    the two are different estimators of the same distribution and must agree to
    sampling noise, which ``tests/test_debris.py`` checks.

    Returns
    -------
    r, n_hat, xi
        Radii in :math:`R_\star`, unit directions, and displacements in
        :math:`R_\star`.
    """
    rng = np.random.default_rng(seed)
    u = rng.random(n_particles)
    r = np.interp(u, star.m / star.m[-1], star.x)
    vec = rng.normal(size=(3, n_particles))
    n_hat = vec / np.linalg.norm(vec, axis=0)
    return r, n_hat, displacement_field(star, q_tde, r, n_hat)


def delta_epsilon(units: UnitSystem, Rp: float) -> float:
    r"""The Rees energy scale :math:`\Delta\varepsilon=GM_{\rm BH}R_\star/R_p^2`, in BH units."""
    return float(units.R_star_bh / Rp**2)


# ----------------------------------------------------------------------
# the stage-two driver
# ----------------------------------------------------------------------
def compute_debris(star: Star, units: UnitSystem, orbit, disruption, backend,
                   q_tde: np.ndarray, n_particles: int = 200_000,
                   seed: int | None = 0, **fallback_kwargs) -> DebrisCloud:
    r"""Run stage two: sample the deformed star and propagate every element.

    Backend-agnostic by construction -- it calls ``backend.debris_constants`` and
    ``backend.fallback_time`` and never learns whether the black hole is
    Newtonian or Kerr. Adding a third case means adding those two functions, not
    editing this one.

    Parameters
    ----------
    q_tde : ndarray, shape (n_modes, 3, 3)
        Mode amplitudes at the disruption moment, from
        :func:`pertde.response.mode_amplitudes` with ``at_tau=disruption.tau``.
    seed
        Fixed by default. An unseeded Monte Carlo makes every figure
        irreproducible and every regression test flaky.
    """
    r, n_hat, xi = sample_star(star, q_tde, n_particles=n_particles, seed=seed)
    position = r * n_hat + xi
    rigid = r * n_hat

    dE, dLz, dQ = backend.debris_constants(orbit, disruption, units, position)
    dE_rigid, _, _ = backend.debris_constants(orbit, disruption, units, rigid)

    kw = dict(spin=orbit.spin, energy=orbit.energy)
    if orbit.kind == "kerr":
        from .backends.kerr import angular_momentum
        kw["Lz"] = angular_momentum(orbit.Rp, orbit.spin)
    kw.update(fallback_kwargs)
    T, fate = backend.fallback_time(dE, dLz, dQ, **kw)

    return DebrisCloud(
        r_star_units=r, n_hat=n_hat, xi=xi, position=position,
        dE=dE, dLz=dLz, dQ=dQ, dE_rigid=dE_rigid,
        fallback_time=T, fate=fate,
        mass_fraction=1.0 / n_particles,
        delta_epsilon=delta_epsilon(units, orbit.Rp),
        R_tde=disruption.R, Rp=orbit.Rp, seed=seed,
    )

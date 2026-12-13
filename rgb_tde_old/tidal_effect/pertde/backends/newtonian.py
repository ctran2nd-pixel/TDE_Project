r"""Newtonian backend: a marginally bound Kepler orbit and its tidal tensor.

Everything is in black hole units (:math:`G=c=M_{\rm BH}=1`), so lengths are in
:math:`GM_{\rm BH}/c^2` and the evolution parameter is coordinate time.

Why a parabola
--------------
Stars reach disruptive orbits by scattering in a nuclear cluster, from distances
of order a parsec, while the pericentre is of order :math:`10^{-6}` pc. The
eccentricity satisfies :math:`1-e\sim10^{-6}`, so over the hours that matter the
orbit is marginally bound. The relativistic statement of the same thing is
:math:`E=1`.

That case has a closed-form solution -- Barker's equation -- so no integration is
needed here at all, and :math:`\dot R`, :math:`\dot\Phi` and
:math:`\dot{\mathcal E}_{ij}` are exact rather than differenced.
"""

from __future__ import annotations

import numpy as np

from ..types import OrbitSolution, TidalField


def pericentre_frequency(Rp: float, mass_ratio: float = 0.0) -> float:
    r"""Return :math:`\Omega_p = \tfrac32\sqrt{GM_{\rm tot}/(2R_p^3)}`.

    Parameters
    ----------
    Rp
        Pericentre distance in :math:`GM_{\rm BH}/c^2`.
    mass_ratio
        :math:`q=M_\star/M_{\rm BH}`. Included in the total mass, which is a
        :math:`10^{-6}` effect for a supermassive black hole and is kept only
        because the published code does it, so the two agree exactly.

    Notes
    -----
    :math:`1/\Omega_p` is the duration of the encounter. The ratio
    :math:`\omega_n/\Omega_p` decides whether a stellar mode responds
    adiabatically, resonantly or impulsively, and is where all the interesting
    physics of this model lives.
    """
    return 1.5 * np.sqrt((1.0 + mass_ratio) / (2.0 * Rp**3))


def default_grid(Rp: float, N: int, mass_ratio: float = 0.0,
                 span_factor: float = 0.012) -> np.ndarray:
    r"""Return the time grid used by the published code.

    The window runs over :math:`|t| \le N f/\Omega_p`, so it is proportional to
    ``N`` and the **step is independent of ``N``**. Raising ``N`` starts the
    integration further out, where the star is genuinely unperturbed, and does
    not refine anything.

    That is a deliberate convention rather than an oversight, but it makes
    "convergence in ``N``" a misleading phrase, so it is stated here and tested
    in ``tests/test_orbits.py``. Pass an explicit grid to refine the step.
    """
    omega_p = pericentre_frequency(Rp, mass_ratio)
    t_end = N * (span_factor / omega_p)
    return np.linspace(-t_end, t_end, N)


def orbit(Rp: float, N: int = 1001, *, spin: float = 0.0, energy: float = 1.0,
          carter: float = 0.0, mass_ratio: float = 0.0,
          tau: np.ndarray | None = None) -> OrbitSolution:
    r"""Solve the marginally bound Kepler orbit in closed form.

    Parameters
    ----------
    Rp
        Pericentre distance in :math:`GM_{\rm BH}/c^2`.
    N
        Number of samples (ignored when ``tau`` is given).
    spin, energy, carter
        Accepted for signature compatibility with the Kerr backend and
        **validated**: a Newtonian orbit has no spin, is marginally bound, and is
        equatorial. Passing anything else raises instead of being ignored.
    mass_ratio
        :math:`q`, used only in :func:`pericentre_frequency`.
    tau
        Explicit time grid, overriding ``N``.

    Notes
    -----
    With :math:`u=\tan(\Phi/2)` the orbit is :math:`R=R_p(1+u^2)` and Barker's
    equation is :math:`\Omega_p t = \tfrac32(u+u^3/3)`, inverted by

    .. math:: u = \Xi - \Xi^{-1}, \qquad
              \Xi = \bigl(\Omega_p t + \sqrt{1+(\Omega_p t)^2}\bigr)^{1/3},

    which is verified algebraically in the notes and numerically in the tests.
    """
    if spin != 0.0:
        raise ValueError(
            f"the Newtonian backend has no spin (got a={spin}); use the kerr "
            "backend for a rotating black hole")
    if energy != 1.0:
        raise ValueError(
            f"the Newtonian backend describes marginally bound orbits only "
            f"(got E={energy}); a bound or unbound Kepler orbit needs a "
            "different parametrisation than Barker's equation")
    if carter != 0.0:
        raise ValueError(
            f"the Newtonian backend is equatorial, so the Carter constant must "
            f"vanish (got Q={carter})")

    omega_p = pericentre_frequency(Rp, mass_ratio)
    if tau is None:
        tau = default_grid(Rp, N, mass_ratio)
    tau = np.asarray(tau, dtype=float)

    s = omega_p * tau
    Xi = np.cbrt(s + np.sqrt(1.0 + s**2))

    Phi = 2.0 * np.arctan(Xi - 1.0 / Xi)
    R = Rp * (Xi**2 - 1.0 + Xi ** (-2))

    Xidot = omega_p * Xi / (3.0 * np.sqrt(1.0 + s**2))
    Rdot = 2.0 * Rp * (Xi**4 - 1.0) * Xidot / Xi**3
    phidot = 2.0 * (1.0 + Xi**2) * Xidot / (1.0 - Xi**2 + Xi**4)

    # For a Newtonian orbit the frame that carries the tidal bulge is simply the
    # non-rotating frame, so the bulge angle is the true anomaly itself.
    return OrbitSolution(
        tau=tau, R=R, Phi=Phi, Rdot=Rdot, phidot=phidot,
        Psi=Phi.copy(), psidot=phidot.copy(),
        Rp=float(Rp), spin=0.0, energy=1.0, carter=0.0, kind="newtonian",
        coord_t=tau.copy(), tdot=np.ones_like(tau),
    )


def tidal_field(orb: OrbitSolution) -> TidalField:
    r"""Return :math:`(\mathcal E_{ij},\ \dot{\mathcal E}_{ij})` along ``orb``.

    Expanding the external potential about the stellar centre,
    :math:`\mathcal E_{ij}=\partial_i\partial_j\Phi_{\rm ext}`, and for a point
    mass at distance :math:`R` along :math:`\hat n`,

    .. math:: \mathcal E_{ij}
              = \frac{1}{R^3}\bigl(\delta_{ij}-3\,\hat n_i\hat n_j\bigr)

    in black hole units. The eigenvalues are :math:`(-2,1,1)/R^3`: stretch along
    the line to the hole, squeeze across it.

    The frame is non-rotating with respect to distant stars, which is the frame
    stellar oscillation modes are defined in. The rotation of the bulge is
    carried by the explicit dependence on :math:`\Psi(t)`.
    """
    if orb.kind != "newtonian":
        raise ValueError(f"expected a newtonian orbit, got {orb.kind!r}")

    N = orb.N
    E = np.zeros((3, 3, N))
    dEdt = np.zeros_like(E)

    c, s = np.cos(orb.Psi), np.sin(orb.Psi)
    R, Rdot, psidot = orb.R, orb.Rdot, orb.psidot

    E[0, 0] = (1.0 - 3.0 * c**2) / R**3
    E[1, 1] = (1.0 - 3.0 * s**2) / R**3
    E[2, 2] = 1.0 / R**3
    E[0, 1] = E[1, 0] = -3.0 * s * c / R**3

    dEdt[0, 0] = -3.0 * (1.0 - 3.0 * c**2) * Rdot / R**4 + 6.0 * c * s * psidot / R**3
    dEdt[1, 1] = -3.0 * (1.0 - 3.0 * s**2) * Rdot / R**4 - 6.0 * c * s * psidot / R**3
    dEdt[2, 2] = -3.0 * Rdot / R**4
    dEdt[0, 1] = dEdt[1, 0] = (
        9.0 * c * s * Rdot - 3.0 * np.cos(2.0 * orb.Psi) * R * psidot) / R**4

    return TidalField(E=E, dEdt=dEdt, orbit=orb)


def specific_angular_momentum(Rp: float) -> float:
    r"""Return :math:`L=\sqrt{2R_p}`, the marginally bound value in BH units."""
    return float(np.sqrt(2.0 * Rp))


# ----------------------------------------------------------------------
# stage two
# ----------------------------------------------------------------------
def debris_constants(orb: OrbitSolution, disruption, units, x_local: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Perturbations to the constants of motion for displaced fluid elements.

    A Newtonian orbit needs only the energy, so ``dLz`` and ``dQ`` are returned
    as zeros to keep the signature interchangeable with the Kerr backend.

    .. math::
       \delta\varepsilon = -\frac{GM_{\rm BH}}{|\mathbf X+\mathbf x|}
                           + \frac{GM_{\rm BH}}{|\mathbf X|}

    evaluated exactly rather than through its linearisation, so the result stays
    valid for elements displaced by a sizeable fraction of :math:`R_{\rm TDE}`.
    The kinetic term cancels between element and centre at this order, because
    the whole star shares one velocity at the instant of disruption.

    Parameters
    ----------
    x_local : ndarray, shape (3, n)
        Positions relative to the stellar centre, in units of :math:`R_\star`.
    """
    R, Phi = disruption.R, disruption.Phi
    com = np.array([R * np.cos(Phi), R * np.sin(Phi), 0.0])[:, None]
    pos = np.asarray(x_local, dtype=float) * units.R_star_bh
    dist = np.linalg.norm(com + pos, axis=0)
    dE = -1.0 / dist + 1.0 / R
    zero = np.zeros_like(dE)
    return dE, zero, zero


def fallback_time(dE: np.ndarray, dLz: np.ndarray, dQ: np.ndarray, *,
                  spin: float = 0.0, Lz: float = 0.0, energy: float = 1.0,
                  **kwargs) -> tuple[np.ndarray, np.ndarray]:
    r"""Kepler return time :math:`T=2\pi GM_{\rm BH}/(2|\varepsilon|)^{3/2}`.

    Returns
    -------
    T : ndarray
        Period in :math:`GM_{\rm BH}/c^3`; ``nan`` for unbound elements.
    fate : ndarray of :class:`~pertde.debris.Fate`
        Newtonian elements are only ever bound or unbound: there is no capture
        channel without a horizon.
    """
    from ..debris import Fate

    dE = np.asarray(dE, dtype=float)
    bound = dE < 0.0
    T = np.full(dE.shape, np.nan)
    T[bound] = 2.0 * np.pi / np.abs(2.0 * dE[bound]) ** 1.5
    fate = np.where(bound, int(Fate.BOUND), int(Fate.UNBOUND)).astype(np.int8)
    return T, fate

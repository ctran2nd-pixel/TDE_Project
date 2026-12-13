r"""Initial states: a given position and velocity, an ellipse, an encounter, a circle.

Every constructor returns a flat state ``y0`` in the :class:`StateLayout` order
(the circle also returns its frequency); none integrates anything.

Mode preparation
----------------
A state needs mode data as well as an orbit, and there are three honest
choices, each with a different meaning:

* ``"zero"`` -- :math:`u=p=0`: unexcited stars, as for an encounter that starts
  far away. At a finite separation this is *not* the response accumulated on
  the way in; increasing the start radius measures that preparation error.
* ``"adiabatic"`` -- instantaneous static tracking,

  .. math:: u_{An}=-\frac{c_{An}}{2\omega_{An}^2}\mathcal E_A(\boldsymbol R),\qquad
            p_{An}=-\frac{c_{An}}{2\omega_{An}^2}\dot{\mathcal E}_A(\boldsymbol R,\boldsymbol V),

  with :math:`\dot{\mathcal E}` the analytic fixed-frame rate
  (:meth:`Binary.tidal_rate`), not a finite difference. For a varying tide this
  differs from the exact forced solution and leaves small free oscillations.
* the exactly periodic driven pattern of a circular orbit, :func:`circular`.

The circular branch
-------------------
For :math:`\boldsymbol n=(\cos\Omega t,\sin\Omega t,0)` the field has a constant
component and a pair rotating at :math:`2\Omega`, so the driven solution at
phase zero is

.. math::
   u_{An,0}=-\frac{c_{An}M_B}{2R^3\omega_{An}^2}\sqrt{\tfrac32},\qquad
   u_{An,1}=\frac{3c_{An}M_B}{2\sqrt2R^3(\omega_{An}^2-4\Omega^2)},\qquad
   p_{An,2}=2\Omega\,u_{An,1},

and radial force balance :math:`F(\Omega)=\Omega^2+a_x/R=0` fixes :math:`\Omega`.
In :math:`z=\Omega^2`, below the first coupled pole,

.. math::
   F(z)=z-\Omega_K^2-\sum_nA_n\Bigl[\frac1{\omega_n^2}+\frac3{\omega_n^2-4z}\Bigr],
   \qquad F''(z)<0,

so :math:`F` is strictly concave: it can have no root, a double root, or two
roots, and the smaller is the one connected to Kepler as the coupling vanishes.
:func:`circular` ports the original bracketing exactly: if the slope
:math:`F'(z)` is already non-positive at :math:`\Omega_K^2` there is no root
above Kepler; otherwise the maximum of :math:`F` (if inside the trial interval)
replaces the upper end, so a second root cannot hide the first by making both
endpoint residuals negative (an earlier version of the original code missed
such roots; its audit 52). Only *coupled* modes (:math:`c>0`) restrict the interval: an
unforced mode stays at zero and has no resonance.

Failures here are physical outcomes and raise
:class:`~bintides.types.NoCircularOrbit`, whose ``reason`` starts with one of
``"contact"``, ``"resonance"`` or ``"no root"``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import root_scalar

from .bodies import Binary
from .system import acceleration, static_response
from .types import NoCircularOrbit, real

#: Mode preparations accepted by :func:`from_position_velocity`.
MODE_STARTS: tuple[str, ...] = ("zero", "adiabatic")

#: Brent tolerances of the circular root search (as in the original code).
_ROOT_TOLERANCES = {"xtol": np.finfo(float).tiny, "rtol": 1e-13}


def from_position_velocity(binary: Binary, R, V, modes: str = "zero") -> np.ndarray:
    r"""State from a relative position and velocity, with the modes prepared as asked.

    Parameters
    ----------
    binary : Binary
    R, V : array_like, shape (3,)
        Relative position (:math:`R_\odot`) and velocity (:math:`R_\odot/t_0`).
    modes : {"zero", "adiabatic"}
        Mode preparation; see the module docstring.

    Returns
    -------
    ndarray, shape (size,)

    Raises
    ------
    ValueError
        If ``modes`` is not one of :data:`MODE_STARTS`, ``R`` or ``V`` is not a
        finite 3-vector, or :math:`|\boldsymbol R|\le R_1+R_2` (the undeformed
        surfaces would overlap or touch).
    """
    if modes not in MODE_STARTS:
        raise ValueError(f"modes must be one of {MODE_STARTS}, got {modes!r}")
    R = np.asarray(R, dtype=float)
    V = np.asarray(V, dtype=float)
    if R.shape != (3,) or V.shape != (3,):
        raise ValueError(f"R and V must each have shape (3,), got {R.shape} and {V.shape}")
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(V))):
        raise ValueError(f"R and V must be finite, got R = {R}, V = {V}")
    r = float(np.sqrt(R @ R))
    if r <= binary.contact_radius:
        raise ValueError(
            f"|R| = {r:.6g} R_sun is not outside contact R1 + R2 = "
            f"{binary.contact_radius:.6g} R_sun: the undeformed surfaces overlap or touch")

    u = np.zeros((binary.n_modes, 5))
    p = np.zeros((binary.n_modes, 5))
    if modes == "adiabatic" and binary.model is not None:
        # nonlinear static state and its rate along the orbit: J du/dt = -d(residual)/dE . dE/dt
        from .system import static_response_nonlinear
        u, H = static_response_nonlinear(binary, R)
        rate = binary.tidal_rate(R, V)
        drive = 0.5 * binary.coupling[:, None] * rate[binary.owner] + binary.model.field_force(u, rate)
        p = np.linalg.solve(H, -drive.ravel()).reshape(u.shape)
    elif modes == "adiabatic":
        u = static_response(binary, R)
        rate = binary.tidal_rate(R, V)[binary.owner]
        p = -(binary.coupling / (2.0 * binary.omega**2))[:, None] * rate
    return binary.layout.pack(R, V, u, p)


def eccentric(binary: Binary, a, e, modes: str = "adiabatic") -> np.ndarray:
    r"""A Kepler ellipse of osculating :math:`(a,e)`, started at apocentre.

    .. math:: \boldsymbol R_0=(a(1+e),0,0),\qquad
              \boldsymbol V_0=\Bigl(0,\sqrt{\frac{(M_1+M_2)(1-e)}{a(1+e)}},0\Bigr).

    These are initial osculating elements only; the coupled orbit does not stay
    on this ellipse. A pericentre inside contact is allowed (the contact event
    then ends the run); the apocentre must be outside it.

    ``e = 0`` gives an instantaneous-adiabatic start on a circle, which is
    **not** the exactly periodic circular orbit and excites small epicycles;
    use :func:`circular` for that.

    Parameters
    ----------
    binary : Binary
    a : float
        Semimajor axis, :math:`R_\odot`, > 0.
    e : float
        Eccentricity, :math:`0\le e<1`.
    modes : {"zero", "adiabatic"}

    Returns
    -------
    ndarray, shape (size,)
    """
    a = real(a, "semimajor axis a", finite=True)
    e = real(e, "eccentricity e", finite=True)
    if a <= 0:
        raise ValueError(f"semimajor axis a must be positive, got {a!r}")
    if not 0.0 <= e < 1.0:
        raise ValueError(f"eccentricity must satisfy 0 <= e < 1 for a bound ellipse, got {e!r}")
    apocentre = a * (1.0 + e)
    speed = np.sqrt(binary.total_mass * (1.0 - e) / apocentre)
    return from_position_velocity(binary, [apocentre, 0.0, 0.0], [0.0, speed, 0.0], modes)


def encounter(binary: Binary, rp, v_inf, R0) -> np.ndarray:
    r"""An incoming point-mass hyperbola (or parabola), started at a finite radius.

    For osculating pericentre :math:`r_p` and speed at infinity
    :math:`v_\infty`,

    .. math::
       h=\sqrt{r_p^2v_\infty^2+2(M_1+M_2)r_p},\qquad
       V_{\phi,0}=\frac h{R_0},\qquad
       V_{R,0}=-\sqrt{v_\infty^2+\frac{2(M_1+M_2)}{R_0}-\frac{h^2}{R_0^2}},

    with :math:`\boldsymbol R_0=(R_0,0,0)`, :math:`\boldsymbol V_0=(V_{R,0},V_{\phi,0},0)`
    and the modes at rest, so :math:`H(0)=\tfrac12\mu v_\infty^2`. The actual
    closest approach is that of the coupled evolution, not :math:`r_p`.

    Parameters
    ----------
    binary : Binary
    rp : float
        Point-mass pericentre, :math:`R_\odot`; must exceed :math:`R_1+R_2`.
    v_inf : float
        Relative speed at infinity, :math:`R_\odot/t_0`, :math:`\ge0`
        (0 is the parabola).
    R0 : float
        Start separation, :math:`R_\odot`; must exceed ``rp``.

    Returns
    -------
    ndarray, shape (size,)
    """
    rp, v_inf, R0 = (real(x, name, finite=True) for x, name in
                     ((rp, "rp"), (v_inf, "v_inf"), (R0, "R0")))
    if v_inf < 0:
        raise ValueError(f"v_inf must be >= 0, got {v_inf!r}")
    if rp <= binary.contact_radius:
        raise ValueError(f"rp = {rp:.6g} R_sun must exceed the contact radius "
                         f"R1 + R2 = {binary.contact_radius:.6g} R_sun")
    if R0 <= rp:
        raise ValueError(f"the start radius R0 = {R0:.6g} must exceed rp = {rp:.6g}")
    M = binary.total_mass
    h = math.sqrt(rp**2 * v_inf**2 + 2.0 * M * rp)
    tangential = h / R0
    radial_squared = v_inf**2 + 2.0 * M / R0 - tangential**2
    if radial_squared < 0:
        # Positive for any R0 > rp in exact arithmetic; only rounding gets here.
        raise ValueError(f"R0 = {R0!r} is too close to rp = {rp!r} to resolve the "
                         "incoming radial velocity")
    return from_position_velocity(
        binary, [R0, 0.0, 0.0], [-math.sqrt(radial_squared), tangential, 0.0], "zero")


def kepler_period(binary: Binary, a) -> float:
    r""":math:`P=2\pi\sqrt{a^3/(M_1+M_2)}` of the point-mass orbit, in :math:`t_0`.

    Parameters
    ----------
    binary : Binary
    a : float
        Semimajor axis, :math:`R_\odot`, > 0.
    """
    a = real(a, "semimajor axis a", finite=True)
    if a <= 0:
        raise ValueError(f"semimajor axis a must be positive, got {a!r}")
    return 2.0 * math.pi * math.sqrt(a**3 / binary.total_mass)


# ----------------------------------------------------------------------
# the periodic circular orbit
# ----------------------------------------------------------------------
def _driven_circular_state(binary: Binary, separation: float, Omega: float) -> np.ndarray:
    r"""The periodic mode pattern at :math:`\boldsymbol R=(R,0,0)` for a trial :math:`\Omega`."""
    c, omega = binary.coupling, binary.omega
    active = c > 0
    field = binary.companion_mass / separation**3
    u = np.zeros((binary.n_modes, 5))
    p = np.zeros((binary.n_modes, 5))
    u[:, 0] = -c * np.sqrt(1.5) * field / (2.0 * omega**2)
    # Masked so an uncoupled mode at 2 Omega = omega stays 0 rather than 0/0.
    u[active, 1] = (3.0 * c[active] * field[active]
                    / (2.0 * np.sqrt(2.0) * (omega[active]**2 - 4.0 * Omega**2)))
    p[:, 2] = 2.0 * Omega * u[:, 1]
    return binary.layout.pack([separation, 0.0, 0.0], [0.0, Omega * separation, 0.0], u, p)


def circular(binary: Binary, separation) -> tuple[np.ndarray, float]:
    r"""The exactly periodic circular orbit on the weak-tide branch.

    Solves :math:`F(\Omega)=\Omega^2+a_x/R=0` with the modes in their driven
    pattern at that same :math:`\Omega` (module docstring), taking the root
    connected to the Kepler rate :math:`\Omega_K=\sqrt{(M_1+M_2)/R^3}`. The
    search interval runs from :math:`\Omega_K` to the smaller of
    :math:`1.1\,\Omega_K` and the float just below half the lowest coupled mode
    frequency; a root outside that interval is not sought. Existence does not
    imply stability.

    With no coupled mode, or with ``binary.backreaction`` off, the orbit is
    Keplerian and :math:`\Omega=\Omega_K` (the modes still take their driven
    pattern, which is why the resonance check comes first).

    Parameters
    ----------
    binary : Binary
    separation : float
        :math:`R`, :math:`R_\odot`.

    Returns
    -------
    y0 : ndarray, shape (size,)
        State at phase zero.
    Omega : float
        Orbital angular frequency, :math:`1/t_0`.

    Raises
    ------
    ValueError
        If ``separation`` is not a finite positive number.
    NoCircularOrbit
        ``reason`` starting ``"contact"`` (:math:`R\le R_1+R_2`),
        ``"resonance"`` (:math:`2\Omega_K\ge` the lowest coupled
        :math:`\omega`) or ``"no root"`` (no weak-tide root in the interval).

    Notes
    -----
    The pericentre events of an integrated circular orbit are roundoff roots
    of :math:`\dot r\equiv0`, not pericentres (see :func:`bintides.evolve.evolve`).
    """
    if binary.model is not None:
        raise NotImplementedError("the periodic circular orbit is not yet solved with nonlinear couplings; "
                                  "use eccentric(..., e=0) for an adiabatic start")
    r = real(separation, "separation", finite=True)
    if r <= 0:
        raise ValueError(f"separation must be positive, got {separation!r}")
    kepler = math.sqrt(binary.total_mass / r**3)
    if r <= binary.contact_radius:
        raise NoCircularOrbit(r, kepler, (
            f"contact: R <= R1 + R2 = {binary.contact_radius:.6g} R_sun "
            "(the undeformed surfaces overlap or touch)"))

    active = binary.coupling > 0
    if np.any(active):
        lowest = int(np.flatnonzero(active)[np.argmin(binary.omega[active])])
        omega_min = float(binary.omega[lowest])
        if 2.0 * kepler >= omega_min:
            body = int(binary.owner[lowest])
            n_pg = int(binary.bodies[body].n_pg[lowest - binary.mode_slices[body].start])
            raise NoCircularOrbit(r, kepler, (
                f"resonance: 2 Omega_K = {2.0 * kepler:.6g} reaches the lowest coupled "
                f"mode frequency omega = {omega_min:.6g} (body {body + 1}, n_pg = {n_pg}); "
                "the driven response diverges there"))

    def state_at(Omega: float) -> np.ndarray:
        return _driven_circular_state(binary, r, Omega)

    def residual(Omega: float) -> float:
        R, _, u, _ = binary.layout.unpack(state_at(Omega))
        return Omega**2 + float(acceleration(binary, R, u)[0]) / r

    if not np.any(active) or not binary.backreaction:
        return state_at(kepler), kepler
    tolerance = 1e-13 * kepler**2
    if abs(residual(kepler)) <= tolerance:
        return state_at(kepler), kepler

    omega_a = binary.omega[active]
    upper = min(1.1 * kepler, float(np.nextafter(0.5 * omega_a.min(), 0.0)))
    weights = (27.0 / (2.0 * binary.mu * r**8)
               * (binary.coupling[active] * binary.companion_mass[active]) ** 2)

    def slope(z: float) -> float:
        """:math:`F'(z)` in :math:`z=\\Omega^2`; decreasing, since F is concave."""
        return 1.0 - float(np.sum(weights / (omega_a**2 - 4.0 * z) ** 2))

    if upper <= kepler:
        raise NoCircularOrbit(r, kepler, (
            f"no root: the search interval is empty (upper end {upper:.6g} <= "
            f"Omega_K = {kepler:.6g})"))
    if slope(kepler**2) <= 0:
        raise NoCircularOrbit(r, kepler, (
            f"no root: the residual already decreases at Omega_K (dF/d(Omega^2) = "
            f"{slope(kepler**2):.6g} <= 0), so by concavity it stays negative above it"))

    if slope(upper**2) < 0:
        peak = root_scalar(slope, bracket=(kepler**2, upper**2), **_ROOT_TOLERANCES).root
        upper = math.sqrt(peak)
    at_upper = residual(upper)
    if abs(at_upper) <= tolerance:
        return state_at(upper), upper
    if at_upper < 0:
        raise NoCircularOrbit(r, kepler, (
            f"no root: the residual's maximum on the branch is negative "
            f"(F = {at_upper:.6g} at Omega = {upper:.6g}, Omega_K = {kepler:.6g})"))

    Omega = root_scalar(residual, bracket=(kepler, upper), **_ROOT_TOLERANCES).root
    return state_at(Omega), float(Omega)

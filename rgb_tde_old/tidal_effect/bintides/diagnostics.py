r"""Observables of a state or a trajectory: energies, angular momenta, shapes.

Everything here is a pure function of ``(binary, y)`` with ``y`` a single state
``(size,)``, a stack of states ``(size, N)``, or a :class:`Trajectory`; outputs
put time on the last axis and drop it for a single state. Nothing here
advances the equations, so a saved trajectory can be re-analysed bit for bit.

Energy
------
.. math::
   E_{\rm orb} = \frac{\mu V^2}{2}-\frac{M_1M_2}{R},\qquad
   E_{{\rm modes},A} = \frac12\sum_{n\in A}(p_n:p_n+\omega_n^2u_n:u_n),\qquad
   E_{\rm int} = \frac12\sum_AQ_A:\mathcal E_A ,

and :math:`H=E_{\rm orb}+\sum_AE_{{\rm modes},A}+E_{\rm int}` is conserved. With
:math:`\dot Q_A=\sum_nc_np_n` the exchange laws (THEORY.md) are

.. math::
   \dot E_{\rm orb} = -\tfrac12\sum_AQ_A:\dot{\mathcal E}_A,\qquad
   \dot E_{{\rm modes},A} = -\tfrac12\dot Q_A:\mathcal E_A,\qquad
   \dot E_{\rm int} = \tfrac12\sum_A(\dot Q_A:\mathcal E_A+Q_A:\dot{\mathcal E}_A),

which sum to zero; :func:`energy_rates` evaluates them with the analytic
:math:`\dot{\mathcal E}` of :mod:`bintides.stf`, never a finite difference.
Omitting :math:`E_{\rm int}` gives a wrong conservation test near pericentre.

Angular momentum
----------------
Rotating a mode tensor turns both of its indices, hence the factor of two in
the Noether charge (audit 29):

.. math::
   \boldsymbol J_{\rm orb}=\mu\boldsymbol R\times\boldsymbol V,\qquad
   J_{{\rm modes},k}=2\sum_n\epsilon_{kij}\,u_{n,i\ell}\,p_{n,j\ell}.

A free circularly polarised mode has :math:`J_z/E=2/\omega`; an axisymmetric
one carries none.

Design notes
------------
* **Point masses.** A body with no modes stores no mode energy, so its
  :func:`binding_fraction` is exactly 0 -- also for
  :meth:`TidalBody.point_mass`, whose binding energy is unknown (``nan``). This
  matches the original point-mass control (real :math:`|U|`, zero modes).
* **Conservation with the backreaction off.** A prescribed orbit does not
  conserve :math:`H`; it conserves :math:`E_{\rm orb}` and
  :math:`\boldsymbol J_{\rm orb}`. :func:`conservation` measures whichever
  quantity the binary actually conserves and says which.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodies import Binary
from .density import l2_displacement, surface_bound, surface_tensors
from .stf import to_tensor
from .types import Trajectory, per_row

#: The original 14 sampled surface directions: the six axes and the eight cube
#: diagonals, shape ``(3, 14)``. Fixed in the Cartesian frame, so the sampled
#: maximum is not rotation invariant (the bound is).
SAMPLED_DIRECTIONS = np.concatenate([
    np.eye(3), -np.eye(3),
    np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / np.sqrt(3.0),
]).T
SAMPLED_DIRECTIONS.flags.writeable = False

#: Numerical floor on the conservation scales, as in the original code.
SCALE_FLOOR = 1e-30

#: The model string recorded in run summaries.
MODEL = "Newtonian conservative monopole-quadrupole dynamical tides"


# ----------------------------------------------------------------------
# input handling
# ----------------------------------------------------------------------
def _states(binary: Binary, y) -> np.ndarray:
    """Return the state array, accepting a :class:`Trajectory`."""
    if not isinstance(binary, Binary):
        raise TypeError(f"expected a Binary, got {type(binary).__name__}")
    if isinstance(y, Trajectory):
        if y.layout.n_modes != binary.n_modes:
            raise ValueError(f"trajectory has {y.layout.n_modes} modes, the binary "
                             f"{binary.n_modes}: not this binary's trajectory")
        y = y.y
    y = np.asarray(y, dtype=float)
    if y.ndim not in (1, 2) or y.shape[0] != binary.layout.size:
        raise ValueError(f"expected y of shape ({binary.layout.size},) or "
                         f"({binary.layout.size}, N), got {y.shape}")
    return y


def _scalar(a: np.ndarray):
    """Turn a 0-d result into a numpy scalar, leave arrays alone."""
    return a[()] if np.ndim(a) == 0 else a


def _dot(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.sum(a * b, axis=axis)


def _orbital_energy(binary: Binary, R: np.ndarray, V: np.ndarray) -> np.ndarray:
    r""":math:`E_{\rm orb}=\tfrac12\mu V^2-M_1M_2/R`, the one place it is written."""
    return 0.5 * binary.mu * _dot(V, V) - binary.masses[0] * binary.masses[1] / np.sqrt(_dot(R, R))


def _nonlinear_potential(binary: Binary, u: np.ndarray) -> np.ndarray:
    """:math:`V_3+V_4` of each body, ``(2,)`` or ``(2, N)``."""
    if u.ndim == 2:
        return binary.model.potential(u).sum(axis=1)
    return np.stack([binary.model.potential(u[..., k]).sum(axis=1) for k in range(u.shape[-1])], axis=-1)


def _per_body(binary: Binary, per_mode: np.ndarray) -> np.ndarray:
    """Sum a per-mode array ``(n[, ...])`` over each body's rows -> ``(2[, ...])``."""
    return np.stack([per_mode[s].sum(axis=0) for s in binary.mode_slices])


# ----------------------------------------------------------------------
# energies
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Energies:
    r"""The energy budget, or its time derivative.

    Attributes
    ----------
    E_orb : float or ndarray, shape (N,)
    E_modes : ndarray, shape (2,) or (2, N)
        Per body.
    E_int : float or ndarray, shape (N,)
    E_total : float or ndarray, shape (N,)
        :math:`H`.
    per_mode : ndarray, shape (n_modes,) or (n_modes, N)
        Each radial mode's oscillator energy (all five components).
    rate : bool
        ``True`` when the fields are time derivatives (:func:`energy_rates`).

    Code units: energy :math:`GM_\odot^2/R_\odot`, power that over :math:`t_0`.
    """

    E_orb: np.ndarray
    E_modes: np.ndarray
    E_int: np.ndarray
    E_total: np.ndarray
    per_mode: np.ndarray
    rate: bool = False

    @property
    def E_modes_total(self) -> np.ndarray:
        """Both bodies' mode energy, shape ``()`` or ``(N,)``."""
        return _scalar(np.sum(self.E_modes, axis=0))

    def summary(self) -> str:
        """The last sample (or the one state), one line per term."""
        last = (lambda a: np.asarray(a)[..., -1]) if np.ndim(self.E_orb) else np.asarray
        d = "d/dt " if self.rate else ""
        E1, E2 = last(self.E_modes)
        return "\n".join([
            f"{d + 'E_orb':<14}: {float(last(self.E_orb)):+.10e}",
            f"{d + 'E_modes':<14}: {E1:+.10e}, {E2:+.10e}",
            f"{d + 'E_int':<14}: {float(last(self.E_int)):+.10e}",
            f"{d + 'H':<14}: {float(last(self.E_total)):+.10e}",
        ])


def energies(binary: Binary, y) -> Energies:
    r"""Orbital, mode, interaction and total energy.

    Parameters
    ----------
    binary : Binary
    y : array_like, shape (size,) or (size, N), or Trajectory

    Returns
    -------
    Energies
        Scalars (numpy floats) for one state, ``(N,)``-arrays otherwise.
    """
    y = _states(binary, y)
    R, V, u, p = binary.layout.unpack(y)
    E_orb = _orbital_energy(binary, R, V)
    per_mode = 0.5 * np.sum(p * p + per_row(binary.omega**2, u.ndim) * u * u, axis=1)
    E_modes = _per_body(binary, per_mode)
    if binary.model is not None:                          # the stars' nonlinear potential V3 + V4
        E_modes = E_modes + _nonlinear_potential(binary, u)
    Q = binary.quadrupole_components(u)
    E_int = 0.5 * np.sum(Q * binary.tidal_components(R), axis=(0, 1))
    return Energies(E_orb=_scalar(E_orb), E_modes=E_modes, E_int=_scalar(E_int),
                    E_total=_scalar(E_orb + E_int + E_modes.sum(axis=0)),
                    per_mode=per_mode)


def energy_rates(binary: Binary, y) -> Energies:
    r"""The exchange laws: rates of change of the orbital, mode and interaction energy.

    Evaluated from :math:`Q`, :math:`\dot Q=\sum c\,p` and the analytic
    :math:`\mathcal E`, :math:`\dot{\mathcal E}` (module docstring). With the
    backreaction on, ``E_total`` is identically zero; with it off the orbit is
    prescribed, :math:`\dot E_{\rm orb}=0`, and ``E_total`` is the power the
    prescribed orbit pumps into the stars.

    Returns
    -------
    Energies
        With ``rate=True``; ``per_mode`` is :math:`-\tfrac12c_np_n:\mathcal E_A`.
    """
    y = _states(binary, y)
    R, V, u, p = binary.layout.unpack(y)
    tail = y.shape[1:]
    field = binary.tidal_components(R)
    rate = binary.tidal_rate(R, V)
    Q = binary.quadrupole_components(u)
    Qdot = binary.quadrupole_rate(u, p)
    work = np.sum(p * field[binary.owner], axis=1)
    per_mode = -0.5 * per_row(binary.coupling, work.ndim) * work
    if binary.model is not None:
        from .system import _nonlinear_force
        per_mode = per_mode - np.sum(p * (_nonlinear_force(binary.model, u, field)
                                          - _nonlinear_force(binary.model, u, 0 * field)), axis=1)
    E_modes = -0.5 * np.sum(Qdot * field, axis=1)
    E_int = 0.5 * np.sum(Qdot * field + Q * rate, axis=(0, 1))
    E_orb = (-0.5 * np.sum(Q * rate, axis=(0, 1)) if binary.backreaction
             else np.zeros(tail))
    return Energies(E_orb=_scalar(E_orb), E_modes=E_modes, E_int=_scalar(E_int),
                    E_total=_scalar(E_orb + E_int + E_modes.sum(axis=0)),
                    per_mode=per_mode, rate=True)


# ----------------------------------------------------------------------
# angular momentum
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AngularMomenta:
    r"""Orbital, mode and total angular momentum, code units :math:`M_\odot R_\odot^2/t_0`.

    Attributes
    ----------
    J_orb, J_modes, J_total : ndarray, shape (3,) or (3, N)
    per_body : ndarray, shape (2, 3) or (2, 3, N)
        Mode angular momentum of each body (the perturbation's, not a rigid
        spin: THEORY.md).
    """

    J_orb: np.ndarray
    J_modes: np.ndarray
    J_total: np.ndarray
    per_body: np.ndarray

    def summary(self) -> str:
        def last(a):
            a = np.asarray(a)
            return a[..., -1] if a.ndim > 1 else a
        fmt = "({:+.6e}, {:+.6e}, {:+.6e})".format
        return "\n".join([
            f"J_orb         : {fmt(*last(self.J_orb))}",
            f"J_modes       : {fmt(*last(self.J_modes))}",
            f"J_total       : {fmt(*last(self.J_total))}",
        ])


def _mode_angular_momentum(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    r""":math:`2\epsilon_{kij}\sum_n u_{n,i\ell}p_{n,j\ell}` for ``(n, 5[, N])`` blocks."""
    U = to_tensor(u, axis=1)
    P = to_tensor(p, axis=1)
    M = np.einsum("nil...,njl...->ij...", U, P)
    return 2.0 * np.stack([M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]])


def angular_momenta(binary: Binary, y) -> AngularMomenta:
    r"""Orbital and mode angular momentum (module docstring).

    Parameters
    ----------
    binary : Binary
    y : array_like, shape (size,) or (size, N), or Trajectory
    """
    y = _states(binary, y)
    R, V, u, p = binary.layout.unpack(y)
    J_orb = binary.mu * np.cross(R, V, axis=0)
    per_body = np.stack([_mode_angular_momentum(u[s], p[s]) for s in binary.mode_slices])
    J_modes = per_body.sum(axis=0)
    return AngularMomenta(J_orb=J_orb, J_modes=J_modes, J_total=J_orb + J_modes,
                          per_body=per_body)


# ----------------------------------------------------------------------
# orbit
# ----------------------------------------------------------------------
def osculating_elements(binary: Binary, R, V) -> dict:
    r"""Point-mass Kepler elements of the relative orbit at :math:`(\boldsymbol R,\boldsymbol V)`.

    .. math::
       \boldsymbol e = \frac{\boldsymbol V\times(\boldsymbol R\times\boldsymbol V)}{M}
       - \boldsymbol n,\qquad
       a = -\frac{M_1M_2}{2E_{\rm orb}},\qquad P=2\pi\sqrt{a^3/M},

    with :math:`M=M_1+M_2`. Inferred elements: they do not say the coupled
    orbit stays on this ellipse.

    Parameters
    ----------
    binary : Binary
    R, V : array_like, shape (3,) or (3, N)

    Returns
    -------
    dict
        ``eccentricity``, ``semimajor_axis`` and ``period`` (``nan`` unless
        bound, :math:`E_{\rm orb}<0`), ``pericentre``
        :math:`h^2/[M(1+e)]` (any conic), ``apocentre`` :math:`a(1+e)`
        (``nan`` unless bound); code units, scalars or ``(N,)``.
    """
    R = np.asarray(R, dtype=float)
    V = np.asarray(V, dtype=float)
    if R.shape[:1] != (3,) or R.ndim > 2 or V.shape != R.shape:
        raise ValueError(f"osculating_elements: R, V must both be (3,) or (3, N), "
                         f"got {R.shape}, {V.shape}")
    M = binary.total_mass
    r = np.sqrt(_dot(R, R))
    h = np.cross(R, V, axis=0)
    e_vec = np.cross(V, h, axis=0) / M - R / r
    e = np.sqrt(_dot(e_vec, e_vec))
    E_orb = _orbital_energy(binary, R, V)
    bound = E_orb < 0
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(bound, -binary.masses[0] * binary.masses[1] / (2.0 * E_orb), np.nan)
        period = np.where(bound, 2.0 * np.pi * np.sqrt(a**3 / M), np.nan)
    return {"eccentricity": _scalar(e), "semimajor_axis": _scalar(a),
            "period": _scalar(period),
            "pericentre": _scalar(_dot(h, h) / (M * (1.0 + e))),
            "apocentre": _scalar(np.where(bound, a * (1.0 + e), np.nan))}


def body_positions(binary: Binary, R) -> np.ndarray:
    r"""Barycentric centres of the bodies.

    :math:`\boldsymbol z_1=M_2\boldsymbol R/M`, :math:`\boldsymbol z_2=-M_1\boldsymbol R/M`.

    Parameters
    ----------
    R : array_like, shape (3,) or (3, N)

    Returns
    -------
    ndarray, shape (2, 3) or (2, 3, N)
    """
    R = np.asarray(R, dtype=float)
    if R.shape[:1] != (3,) or R.ndim > 2:
        raise ValueError(f"body_positions: R must be (3,) or (3, N), got {R.shape}")
    weights = np.array([binary.masses[1], -binary.masses[0]]) / binary.total_mass
    return per_row(weights, R.ndim + 1) * R


def apsidal_advance(traj: Trajectory) -> float:
    r"""Mean pericentre advance per radial period, degrees.

    The mean of the unwrapped differences of the pericentre-event angles
    :math:`\arctan2(R_y,R_x)` (the original bound example's
    ``mean_apsidal_advance_degrees``).

    Raises
    ------
    ValueError
        With fewer than two pericentre events, or on an orbit that is
        :attr:`Trajectory.circular_to_rounding`, whose events are roundoff roots.
    """
    events = traj.pericentres
    if len(events) < 2:
        raise ValueError(f"apsidal advance needs at least two pericentres, got {len(events)}")
    if traj.circular_to_rounding:
        raise ValueError("the orbit is circular to rounding: its pericentre events are "
                         "roundoff roots and define no apsidal advance")
    R_ev = traj.layout.unpack(events.states)[0]
    angles = np.unwrap(np.arctan2(R_ev[1], R_ev[0]))
    return float(np.rad2deg(np.mean(np.diff(angles))))


# ----------------------------------------------------------------------
# shape
# ----------------------------------------------------------------------
def displacement_amplitudes(binary: Binary, y) -> tuple[np.ndarray, np.ndarray]:
    r"""Each body's physical STF amplitudes :math:`q_n` (via :meth:`TidalBody.displacement_amplitudes`).

    Returns
    -------
    q1, q2 : ndarray, shapes (k_A, 5) or (k_A, 5, N)
        Feed one time of these to :mod:`bintides.density`.
    """
    u = binary.layout.unpack(_states(binary, y))[2]
    return tuple(body.displacement_amplitudes(u[s])
                 for body, s in zip(binary.bodies, binary.mode_slices))


def quadrupoles(binary: Binary, y) -> np.ndarray:
    r"""Mass quadrupole tensors :math:`Q_A=\sum_nc_nu_n`.

    Returns
    -------
    ndarray, shape (2, 3, 3) or (2, 3, 3, N)
        In :math:`M_\odot R_\odot^2`.
    """
    y = _states(binary, y)
    return to_tensor(binary.quadrupole_components(binary.layout.unpack(y)[2]), axis=1)


def rms_displacement(binary: Binary, y) -> np.ndarray:
    r"""Mass-weighted rms displacement over :math:`R_A`.

    :math:`[\sum_{n\in A}u_n:u_n/(M_AR_A^2)]^{1/2}`, equal by mode orthogonality
    to :math:`[\int\rho|\boldsymbol\xi|^2d^3r/(M_AR_A^2)]^{1/2}`.

    Returns
    -------
    ndarray, shape (2,) or (2, N)
    """
    y = _states(binary, y)
    u = binary.layout.unpack(y)[2]
    total = _per_body(binary, np.sum(u * u, axis=1))
    return np.sqrt(total / per_row(binary.masses * binary.radii**2, y.ndim))


def _surface(binary: Binary, y) -> tuple[np.ndarray, np.ndarray]:
    """Surface tensors of both bodies, ``(3, 3, 2[, N])`` each."""
    tail = y.shape[1:]
    S_r = np.zeros((3, 3, 2) + tail)
    S_h = np.zeros((3, 3, 2) + tail)
    for A, q in enumerate(displacement_amplitudes(binary, y)):
        if q.shape[0]:
            S_r[:, :, A], S_h[:, :, A] = surface_tensors(binary.bodies[A], q)
    return S_r, S_h


def surface_displacement(binary: Binary, y) -> tuple[np.ndarray, np.ndarray]:
    r"""Linear surface displacement :math:`|\boldsymbol\xi|/R_A`: sampled and bounded.

    Returns
    -------
    sampled : ndarray, shape (2,) or (2, N)
        Maximum over :data:`SAMPLED_DIRECTIONS` -- a lower estimate of the
        all-direction maximum.
    bound : ndarray, shape (2,) or (2, N)
        :func:`bintides.density.surface_bound` -- a rigorous upper bound.
        ``sampled <= bound`` always.
    """
    y = _states(binary, y)
    S_r, S_h = _surface(binary, y)
    tail = y.shape[1:]
    s = SAMPLED_DIRECTIONS.reshape((3, 1, 14) + (1,) * len(tail))
    xi = l2_displacement(S_r[:, :, :, None], S_h[:, :, :, None], s)
    sampled = np.max(np.sqrt(np.sum(xi * xi, axis=0)), axis=1)
    return sampled, surface_bound(S_r, S_h)


def enclosure_gap(binary: Binary, y) -> np.ndarray:
    r""":math:`R-\sum_A(1+b_A)R_A`, with :math:`b_A` the rigorous surface bound.

    Positive: the deformed surfaces lie in disjoint spheres at that sample (a
    sufficient, not necessary, condition for no contact). Code units; shape
    ``()`` or ``(N,)``.
    """
    y = _states(binary, y)
    R = binary.layout.unpack(y)[0]
    return _gap(binary, np.sqrt(_dot(R, R)), surface_displacement(binary, y)[1])


def _gap(binary: Binary, separation, bound) -> np.ndarray:
    return _scalar(separation - np.sum((1.0 + bound) * per_row(binary.radii, bound.ndim),
                                       axis=0))


def binding_fraction(binary: Binary, y) -> np.ndarray:
    r""":math:`E_{{\rm modes},A}/(|U_A|GM_A^2/R_A)`, a diagnostic, not a disruption criterion.

    A body without modes returns exactly 0 (it stores no mode energy), even
    when its binding energy is unknown (:meth:`TidalBody.point_mass`).

    Returns
    -------
    ndarray, shape (2,) or (2, N)
    """
    return _binding_fraction(binary, energies(binary, _states(binary, y)).E_modes)


def _binding_fraction(binary: Binary, E_modes: np.ndarray) -> np.ndarray:
    out = np.zeros_like(E_modes)
    for A, body in enumerate(binary.bodies):
        if body.n_modes:
            out[A] = E_modes[A] / body.binding_energy
    return out


def observables(binary: Binary, y) -> dict:
    r"""The original code's 16 diagnostics, by their original names, time on the last axis.

    Keys: ``separation, radial_velocity, E_orb, E_modes, E_interaction,
    E_total, J_orb, J_modes, J_total, eccentricity, quadrupoles,
    rms_displacement_fraction, surface_displacement_sampled,
    surface_displacement_upper_bound, surface_enclosure_gap,
    mode_binding_fraction``. The original ``compute_diagnostics`` put time first.
    """
    y = _states(binary, y)
    R, V = binary.layout.unpack(y)[:2]
    r = np.sqrt(_dot(R, R))
    E = energies(binary, y)
    J = angular_momenta(binary, y)
    sampled, bound = surface_displacement(binary, y)
    return {
        "separation": _scalar(r),
        "radial_velocity": _scalar(_dot(R, V) / r),
        "E_orb": E.E_orb,
        "E_modes": E.E_modes,
        "E_interaction": E.E_int,
        "E_total": E.E_total,
        "J_orb": J.J_orb,
        "J_modes": J.J_modes,
        "J_total": J.J_total,
        "eccentricity": osculating_elements(binary, R, V)["eccentricity"],
        "quadrupoles": quadrupoles(binary, y),
        "rms_displacement_fraction": rms_displacement(binary, y),
        "surface_displacement_sampled": sampled,
        "surface_displacement_upper_bound": bound,
        "surface_enclosure_gap": _gap(binary, r, bound),
        "mode_binding_fraction": _binding_fraction(binary, E.E_modes),
    }


# ----------------------------------------------------------------------
# conservation and the run summary
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Conservation:
    r"""How well a trajectory conserves what its equations conserve.

    With the backreaction on, the conserved pair is :math:`(H,\boldsymbol J)`;
    with it off (prescribed orbit), :math:`(E_{\rm orb},\boldsymbol J_{\rm orb})`
    -- recorded in ``conserved``.

    Attributes
    ----------
    conserved : str
        ``"H, J_total"`` or ``"E_orb, J_orb"``.
    energy_error : float
        :math:`\max_t|E(t)-E(0)|` of the conserved energy, code units.
    energy_reference_scale : float
        :math:`\max(|E_{\rm orb}(0)|,\ \max_t\sum_AE_{{\rm modes},A},\ 10^{-30})`.
    energy_exchange_scale : float
        :math:`\max(\max_t|\Delta E_{\rm orb}|,\ \max_t|\Delta\sum_AE_{{\rm modes},A}|,\ 10^{-30})`.
        Meaningless for a point-mass control, which exchanges nothing.
    energy_error_over_reference_scale, energy_error_over_exchange_scale : float
    angular_momentum_error : float
        :math:`\max_t\|\boldsymbol J(t)-\boldsymbol J(0)\|/\max(\|\boldsymbol J(0)\|,10^{-30})`.
    angular_momentum_scale : float
        The denominator (:math:`10^{-30}` for a radial infall).
    """

    conserved: str
    energy_error: float
    energy_reference_scale: float
    energy_exchange_scale: float
    energy_error_over_reference_scale: float
    energy_error_over_exchange_scale: float
    angular_momentum_error: float
    angular_momentum_scale: float

    def summary(self) -> str:
        return "\n".join([
            f"conserved     : {self.conserved}",
            f"max |dE|      : {self.energy_error:.3e} code "
            f"({self.energy_error_over_reference_scale:.3e} of reference, "
            f"{self.energy_error_over_exchange_scale:.3e} of exchange)",
            f"max |dJ|/|J0| : {self.angular_momentum_error:.3e}",
        ])


def conservation(binary: Binary, traj) -> Conservation:
    r"""Drift of the conserved energy and angular momentum along a trajectory.

    Parameters
    ----------
    binary : Binary
    traj : Trajectory or array_like, shape (size, N)
        Samples in time order; the first is the reference.
    """
    y = _states(binary, traj)
    if y.ndim != 2:
        raise ValueError("conservation needs a trajectory (size, N), not one state")
    E = energies(binary, y)
    J = angular_momenta(binary, y)
    modes = E.E_modes.sum(axis=0)
    if binary.backreaction:
        conserved, energy, momentum = "H, J_total", E.E_total, J.J_total
    else:
        conserved, energy, momentum = "E_orb, J_orb", E.E_orb, J.J_orb
    error = float(np.max(np.abs(energy - energy[0])))
    reference = max(abs(float(E.E_orb[0])), float(modes.max()), SCALE_FLOOR)
    exchange = max(float(np.max(np.abs(E.E_orb - E.E_orb[0]))),
                   float(np.max(np.abs(modes - modes[0]))), SCALE_FLOOR)
    J_scale = max(float(np.linalg.norm(momentum[:, 0])), SCALE_FLOOR)
    J_error = float(np.max(np.linalg.norm(momentum - momentum[:, :1], axis=0)))
    return Conservation(conserved=conserved, energy_error=error,
                        energy_reference_scale=reference, energy_exchange_scale=exchange,
                        energy_error_over_reference_scale=error / reference,
                        energy_error_over_exchange_scale=error / exchange,
                        angular_momentum_error=J_error / J_scale,
                        angular_momentum_scale=J_scale)


def _floats(a) -> list:
    return [float(v) for v in np.asarray(a).ravel()]


def run_summary(binary: Binary, traj: Trajectory) -> dict:
    r"""The original run-metadata dictionary, recomputed from a trajectory.

    Same keys and meaning as the original ``integrate._metadata``,
    plus ``backreaction``, ``mode_kinds``, ``conserved``, ``n_samples``,
    ``version``, and ``mean_apsidal_advance_degrees`` when
    :func:`apsidal_advance` is defined. Strict JSON (no ``nan``): a missing
    solver entry is ``None``. Lengths in :math:`R_\odot`, energies in code
    units, unit factors in SI, as before.

    Notes
    -----
    ``integration_seconds`` is the solver's wall time (``traj.solver['seconds']``),
    no longer including the diagnostics.
    """
    from . import __version__

    if not isinstance(traj, Trajectory):
        raise TypeError(f"run_summary needs a Trajectory, got {type(traj).__name__}")
    units = binary.units
    obs = observables(binary, traj)
    cons = conservation(binary, traj)
    events = traj.pericentres
    R_ev = traj.layout.unpack(events.states)[0] if len(events) else np.zeros((3, 0))
    solver = traj.solver
    max_step = solver.get("max_step")
    if max_step is not None and not np.isfinite(max_step):
        max_step = None
    model = MODEL if binary.backreaction else MODEL + " (prescribed orbit, no backreaction)"
    out = {
        "label": traj.meta.get("label", ""),
        "model": model,
        "star_names": [b.name for b in binary.bodies],
        "masses_msun": _floats(binary.masses),
        "radii_rsun": _floats(binary.radii),
        "mode_orders": [b.n_pg.tolist() for b in binary.bodies],
        "mode_kinds": [b.kind for b in binary.bodies],
        "backreaction": binary.backreaction,
        "rtol": solver.get("rtol"),
        "atol": solver.get("atol"),
        "max_step": max_step,
        "nfev": solver.get("nfev"),
        "accepted_steps": solver.get("accepted_steps"),
        "integration_seconds": solver.get("seconds"),
        "termination": traj.termination,
        "n_samples": traj.N,
        "time_unit_seconds": float(units.time_s),
        "energy_unit_joule": float(units.energy_J),
        "angular_momentum_unit_si": float(units.angular_momentum_si),
        "duration_seconds": float(units.to_cgs(traj.t[-1], "time")),
        "minimum_sampled_separation_rsun": float(obs["separation"].min()),
        "conserved": cons.conserved,
        "max_abs_energy_error": cons.energy_error,
        "energy_reference_scale": cons.energy_reference_scale,
        "energy_exchange_scale": cons.energy_exchange_scale,
        "energy_error_over_reference_scale": cons.energy_error_over_reference_scale,
        "energy_error_over_exchange_scale": cons.energy_error_over_exchange_scale,
        "relative_angular_momentum_error": cons.angular_momentum_error,
        "E_orb_initial": float(obs["E_orb"][0]),
        "E_orb_final": float(obs["E_orb"][-1]),
        "E_modes_final": _floats(obs["E_modes"][:, -1]),
        "E_interaction_final": float(obs["E_interaction"][-1]),
        "max_mode_binding_fraction": _floats(obs["mode_binding_fraction"].max(axis=1)),
        "max_rms_displacement_fraction": _floats(obs["rms_displacement_fraction"].max(axis=1)),
        "max_sampled_surface_displacement": _floats(
            obs["surface_displacement_sampled"].max(axis=1)),
        "max_surface_displacement_bound": _floats(
            obs["surface_displacement_upper_bound"].max(axis=1)),
        "minimum_surface_enclosure_gap_rsun": float(obs["surface_enclosure_gap"].min()),
        "pericenter_times": _floats(events.times),
        "pericenter_radii_rsun": _floats(np.sqrt(_dot(R_ev, R_ev))),
        "pericenter_angles": _floats(np.arctan2(R_ev[1], R_ev[0])),
        "version": __version__,
    }
    try:
        out["mean_apsidal_advance_degrees"] = apsidal_advance(traj)
    except ValueError:
        pass
    return out

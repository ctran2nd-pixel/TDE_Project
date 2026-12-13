r"""The equations of motion: one Hamiltonian, the orbit and the modes it couples.

This module is the physical core. Everything else either prepares a state
(:mod:`bintides.initial`), integrates it (:mod:`bintides.evolve`) or measures
it (:mod:`bintides.diagnostics`); only here do the forces appear.

The Hamiltonian
---------------
For the relative orbit :math:`\boldsymbol R=\boldsymbol z_1-\boldsymbol z_2`
(momentum :math:`\mu\boldsymbol V`) and the canonical mode variables of
:mod:`bintides.bodies`,

.. math::
   H = \frac{\mu V^2}{2} - \frac{M_1M_2}{R}
       + \frac12\sum_{A,n}\bigl(p_{An}:p_{An}+\omega_{An}^2u_{An}:u_{An}\bigr)
       + \frac12\sum_A Q_A:\mathcal E_A ,
   \qquad Q_A=\sum_n c_{An}u_{An},\quad
   \mathcal E_A = M_B\,\frac{\delta-3\boldsymbol n\boldsymbol n}{R^3}.

Hamilton's equations are

.. math::
   \dot{\boldsymbol R}=\boldsymbol V, \qquad
   \mu\dot{\boldsymbol V} = -\frac{M_1M_2}{R^2}\boldsymbol n
      + \frac{3}{R^4}\sum_A M_B\Bigl[Q_A\boldsymbol n
      - \tfrac52\,(\boldsymbol n\!\cdot\!Q_A\!\cdot\!\boldsymbol n)\,\boldsymbol n\Bigr],

.. math::
   \dot u_{An}=p_{An}, \qquad
   \dot p_{An}=-\omega_{An}^2u_{An}-\frac{c_{An}}{2}\,\mathcal E_A .

The tidal force follows from :math:`\tfrac12Q_A:\mathcal E_A
=-\tfrac{3M_B}{2R^3}Q_{A,nn}` and :math:`\partial_in_j=(\delta_{ij}-n_in_j)/R`.
Note the three different masses: :math:`M_B` in the field on body :math:`A`,
:math:`M_1+M_2` in the point-mass acceleration, :math:`\mu` converting the
tidal force to an acceleration. They stay distinct for equal stars too.

Why the force is taken at fixed :math:`u`
-----------------------------------------
:math:`\dot{\boldsymbol V}=-\mu^{-1}\partial H/\partial\boldsymbol R` is a
partial derivative at fixed :math:`(\boldsymbol V,u,p)`, because :math:`u` is
an independent canonical coordinate. This is a real trap, not pedantry: in the
static limit :math:`u\to u^{\rm ad}(\boldsymbol R)=-c\,\mathcal E/(2\omega^2)`,
the interaction energy becomes :math:`-\tfrac12\lambda\,\mathcal E:\mathcal E`
while the restoring energy becomes :math:`+\tfrac14\lambda\,\mathcal E:\mathcal E`,
so the effective potential is

.. math::
   U_{\rm eff} = -\frac{M_1M_2}{R}-\frac{3}{2R^6}\bigl(M_2^2\lambda_1+M_1^2\lambda_2\bigr),
   \qquad
   F_R = -\frac{M_1M_2}{R^2}-\frac{9}{R^7}\bigl(M_2^2\lambda_1+M_1^2\lambda_2\bigr).

Differentiating the interaction energy alone *after* substituting
:math:`u^{\rm ad}` gives twice this tidal force. Differentiating at fixed
:math:`u` and then substituting gives exactly :math:`F_R` (the envelope theorem:
:math:`u^{\rm ad}` minimises the :math:`u`-dependent energy, so its own
:math:`R`-dependence drops out). :func:`static_radial_force` is the reference
the tests hold :func:`tidal_acceleration` to.

``backreaction=False``: the prescribed-orbit limit
--------------------------------------------------
With :attr:`Binary.backreaction` off, :func:`tidal_acceleration` is zero: the
orbit is a point-mass Kepler orbit driving the modes, the approximation
:mod:`pertde` makes. The modes started from rest then integrate pertde's
retarded convolution, so :math:`E_{\rm modes}` equals its :math:`E_Q`.
:math:`H` is not conserved (nothing pays for the work done on the stars);
:math:`E_{\rm orb}` is.

The hot loop
------------
:func:`rhs` returns a closure for :func:`scipy.integrate.solve_ivp`, called
~:math:`10^5` times per run. It precomputes every per-mode constant once, does
the six orbital numbers in plain floating point (the STF contractions are
written out for the fixed basis of :mod:`bintides.stf`, so
:math:`n\!\cdot\!Q\!\cdot\!n=\sum_aQ_a\,n\!\cdot\!B_a\!\cdot\!n` reuses the field
components) and uses three array operations for the modes. It skips input
validation, which the public functions here perform; the tests hold the two
paths equal.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .bodies import Binary
from .stf import _position, to_tensor
from .types import check_modes, per_row

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT6 = 1.0 / math.sqrt(6.0)
_SQRT2 = math.sqrt(2.0)


def _modes(binary: Binary, u, R, what: str) -> np.ndarray:
    """``u`` checked to be ``(n_modes, 5)`` plus the trailing shape of ``R``."""
    return check_modes(u, binary.n_modes, what, tail=np.shape(R)[1:])


def _separation(separation, what: str) -> np.ndarray:
    r = np.asarray(separation, dtype=float)
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError(f"{what}: the separation must be finite and positive, got {separation!r}")
    return r


# ----------------------------------------------------------------------
# forces
# ----------------------------------------------------------------------
def point_mass_acceleration(binary: Binary, R) -> np.ndarray:
    r"""Kepler part of the relative acceleration, :math:`-(M_1+M_2)\boldsymbol n/R^2`.

    Parameters
    ----------
    binary : Binary
    R : array_like, shape (3,) or (3, N)
        Relative position :math:`\boldsymbol z_1-\boldsymbol z_2`, :math:`R_\odot`.

    Returns
    -------
    ndarray, shape (3,) or (3, N)
        :math:`R_\odot/t_0^2`.
    """
    r, n = _position(R, "point_mass_acceleration")
    return -binary.total_mass * n / r**2


def tidal_acceleration(binary: Binary, R, u) -> np.ndarray:
    r"""Backreaction of both quadrupoles on the orbit, taken at fixed :math:`u`.

    .. math::
       \boldsymbol a_{\rm tide} = \frac{3}{\mu R^4}\Bigl[\bar Q\boldsymbol n
           - \tfrac52(\boldsymbol n\!\cdot\!\bar Q\!\cdot\!\boldsymbol n)\boldsymbol n\Bigr],
       \qquad \bar Q = \sum_A M_BQ_A .

    Each :math:`Q_A` includes its quadratic term when nonlinear couplings are
    attached; in the linear limit :math:`\bar Q=\sum_n c_nM_{B(n)}u_n`.

    Identically zero when ``binary.backreaction`` is False (the prescribed-orbit
    limit of the module docstring); ``u`` is still validated.

    Parameters
    ----------
    binary : Binary
    R : array_like, shape (3,) or (3, N)
    u : array_like, shape (n_modes, 5) or (n_modes, 5, N)
        Canonical mode coordinates, :math:`M_\odot^{1/2}R_\odot`.

    Returns
    -------
    ndarray, shape (3,) or (3, N)
        :math:`R_\odot/t_0^2`.
    """
    r, n = _position(R, "tidal_acceleration")
    u = _modes(binary, u, n, "tidal_acceleration")
    if not binary.backreaction:
        return np.zeros_like(n)
    if binary.model is None:
        weighted = np.tensordot(binary.coupling * binary.companion_mass, u, axes=(0, 0))
    else:                                   # Q_A includes the quadratic part sum beta STF(U U)
        weighted = np.tensordot(binary.masses[::-1], binary.quadrupole_components(u), axes=(0, 0))
    Qn = np.einsum("ij...,j...->i...", to_tensor(weighted, axis=0), n)
    Qnn = np.sum(n * Qn, axis=0)
    return 3.0 / (binary.mu * r**4) * (Qn - 2.5 * Qnn * n)


def acceleration(binary: Binary, R, u) -> np.ndarray:
    r""":math:`\dot{\boldsymbol V}`: :func:`point_mass_acceleration` plus :func:`tidal_acceleration`.

    Shapes as in :func:`tidal_acceleration`.
    """
    return point_mass_acceleration(binary, R) + tidal_acceleration(binary, R, u)


def mode_force(binary: Binary, R, u) -> np.ndarray:
    r"""Canonical mode force, including the nonlinear Hamiltonian when present.

    The linear part is
    :math:`\dot p_{An}=-\omega_{An}^2u_{An}-\tfrac12c_{An}\mathcal E_A(\boldsymbol R)`.
    Nonlinear couplings add
    :math:`-\partial(V_3+V_4+\tfrac12 Q_2:\mathcal E)/\partial u_{An}`.

    The factor :math:`\tfrac12` is the canonical normalisation, not a choice:
    with it the same :math:`H` gives this forcing and the orbital backreaction.

    Parameters
    ----------
    binary : Binary
    R : array_like, shape (3,) or (3, N)
    u : array_like, shape (n_modes, 5) or (n_modes, 5, N)

    Returns
    -------
    ndarray, shape (n_modes, 5) or (n_modes, 5, N)
        :math:`M_\odot^{1/2}R_\odot/t_0^2`.
    """
    _, n = _position(R, "mode_force")
    u = _modes(binary, u, n, "mode_force")
    fields = binary.tidal_components(R)
    field = fields[binary.owner]
    force = -per_row(binary.omega**2, u.ndim) * u - per_row(0.5 * binary.coupling, u.ndim) * field
    if binary.model is not None:
        force = force - _nonlinear_force(binary.model, u, fields)
    return force


def _nonlinear_force(model, u, fields) -> np.ndarray:
    """:math:`\\partial(V_3+V_4+\\tfrac12Q_2:\\mathcal E)/\\partial u` for one or many states."""
    if u.ndim == 2:
        return model.gradient(u) + model.field_force(u, fields)
    return np.stack([model.gradient(u[..., k]) + model.field_force(u[..., k], fields[..., k])
                     for k in range(u.shape[-1])], axis=-1)


# ----------------------------------------------------------------------
# the right-hand side for the integrator
# ----------------------------------------------------------------------
def rhs(binary: Binary) -> Callable[[float, np.ndarray], np.ndarray]:
    r"""Build :math:`f(t,y)=\dot y` for :func:`scipy.integrate.solve_ivp`.

    The equations are autonomous; ``t`` is accepted for the solver interface
    and ignored.

    Parameters
    ----------
    binary : Binary
        Frozen, with read-only arrays, so the constants captured here cannot
        go stale.

    Returns
    -------
    callable
        ``f(t, y)``. For ``y`` of shape ``(size,)`` (what ``solve_ivp`` passes)
        it runs the fast path described in the module docstring and returns a
        new ``(size,)`` array. For ``y`` of shape ``(size, N)`` it evaluates the
        public functions instead, column by column in one vectorised call --
        for checks, not speed. No other input is validated on the fast path.
    """
    if binary.model is not None:
        return _rhs_nonlinear(binary)
    layout = binary.layout
    size = layout.size
    n = binary.n_modes
    iu, ip = layout.u_slice.start, layout.p_slice.start
    total_mass = binary.total_mass
    tide = 3.0 / binary.mu if binary.backreaction else 0.0
    weight = binary.coupling * binary.companion_mass
    neg_omega2 = -(binary.omega**2)[:, None]
    half_weight = (0.5 * weight)[:, None]

    def f(t, y):
        if y.ndim != 1:
            return _rhs_many(binary, y)
        x, yy, z, vx, vy, vz = y[:6].tolist()
        r2 = x * x + yy * yy + z * z
        r = math.sqrt(r2)
        nx, ny, nz = x / r, yy / r, z / r
        # n.B_a.n for the five basis tensors of bintides.stf.
        s0 = (2.0 * nz * nz - nx * nx - ny * ny) * _INV_SQRT6
        s1 = (nx * nx - ny * ny) * _INV_SQRT2
        s2 = _SQRT2 * nx * ny
        s3 = _SQRT2 * nx * nz
        s4 = _SQRT2 * ny * nz
        k = -3.0 / (r2 * r)
        u = y[iu:ip].reshape(n, 5)

        g = -total_mass / r2
        ax, ay, az = g * nx, g * ny, g * nz
        if tide:
            q0, q1, q2, q3, q4 = (weight @ u).tolist()
            qxx = q1 * _INV_SQRT2 - q0 * _INV_SQRT6
            qyy = -q1 * _INV_SQRT2 - q0 * _INV_SQRT6
            qzz = 2.0 * q0 * _INV_SQRT6
            qxy, qxz, qyz = q2 * _INV_SQRT2, q3 * _INV_SQRT2, q4 * _INV_SQRT2
            qnn = q0 * s0 + q1 * s1 + q2 * s2 + q3 * s3 + q4 * s4
            c = tide / (r2 * r2)
            radial = 2.5 * c * qnn
            ax += c * (qxx * nx + qxy * ny + qxz * nz) - radial * nx
            ay += c * (qxy * nx + qyy * ny + qyz * nz) - radial * ny
            az += c * (qxz * nx + qyz * ny + qzz * nz) - radial * nz

        out = np.empty(size)
        out[0], out[1], out[2], out[3], out[4], out[5] = vx, vy, vz, ax, ay, az
        out[iu:ip] = y[ip:]
        out[ip:] = (neg_omega2 * u
                    - half_weight * np.array((k * s0, k * s1, k * s2, k * s3, k * s4))
                    ).ravel()
        return out

    return f


def _rhs_nonlinear(binary: Binary) -> Callable[[float, np.ndarray], np.ndarray]:
    r"""The right-hand side with nonlinear couplings (:mod:`bintides.nonlinear`).

    Same orbital algebra as the linear fast path, with :math:`Q_A` including
    :math:`\sum\beta\,{\rm STF}(U_nU_m)` and the mode force including
    :math:`-\partial(V_3+V_4+\tfrac12Q_2:\mathcal E)/\partial u`.
    """
    layout = binary.layout
    size = layout.size
    n = binary.n_modes
    iu, ip = layout.u_slice.start, layout.p_slice.start
    total_mass = binary.total_mass
    tide = 3.0 / binary.mu if binary.backreaction else 0.0
    model = binary.model
    slices = binary.mode_slices
    coupling = binary.coupling
    companion = binary.masses[::-1].copy()
    neg_omega2 = -(binary.omega**2)[:, None]
    half_c = (0.5 * coupling)[:, None]
    owner = binary.owner

    def f(t, y):
        if y.ndim != 1:
            return _rhs_many(binary, y)
        x, yy, z, vx, vy, vz = y[:6].tolist()
        r2 = x * x + yy * yy + z * z
        r = math.sqrt(r2)
        nx, ny, nz = x / r, yy / r, z / r
        s = np.array(((2.0 * nz * nz - nx * nx - ny * ny) * _INV_SQRT6, (nx * nx - ny * ny) * _INV_SQRT2,
                      _SQRT2 * nx * ny, _SQRT2 * nx * nz, _SQRT2 * ny * nz))
        fields = (companion * (-3.0 / (r2 * r)))[:, None] * s[None, :]          # (2, 5)
        u = y[iu:ip].reshape(n, 5)

        g = -total_mass / r2
        ax, ay, az = g * nx, g * ny, g * nz
        if tide:
            Q = np.stack([coupling[sl] @ u[sl] for sl in slices]) + model.quadrupole(u)
            q0, q1, q2, q3, q4 = (companion @ Q).tolist()
            qxx = q1 * _INV_SQRT2 - q0 * _INV_SQRT6
            qyy = -q1 * _INV_SQRT2 - q0 * _INV_SQRT6
            qzz = 2.0 * q0 * _INV_SQRT6
            qxy, qxz, qyz = q2 * _INV_SQRT2, q3 * _INV_SQRT2, q4 * _INV_SQRT2
            qnn = float(np.dot((q0, q1, q2, q3, q4), s))
            c = tide / (r2 * r2)
            radial = 2.5 * c * qnn
            ax += c * (qxx * nx + qxy * ny + qxz * nz) - radial * nx
            ay += c * (qxy * nx + qyy * ny + qyz * nz) - radial * ny
            az += c * (qxz * nx + qyz * ny + qzz * nz) - radial * nz

        out = np.empty(size)
        out[0], out[1], out[2], out[3], out[4], out[5] = vx, vy, vz, ax, ay, az
        out[iu:ip] = y[ip:]
        out[ip:] = (neg_omega2 * u - half_c * fields[owner]
                    - model.gradient(u) - model.field_force(u, fields)).ravel()
        return out

    return f


def _rhs_many(binary: Binary, y) -> np.ndarray:
    """The right-hand side for ``(size,)`` or ``(size, N)`` states via the public functions."""
    R, V, u, p = binary.layout.unpack(np.asarray(y, dtype=float))
    return binary.layout.pack(V, acceleration(binary, R, u), p, mode_force(binary, R, u))


# ----------------------------------------------------------------------
# the static (adiabatic) limit
# ----------------------------------------------------------------------
def static_response(binary: Binary, R) -> np.ndarray:
    r"""Adiabatic mode coordinates :math:`u^{\rm ad}_{An}=-c_{An}\mathcal E_A/(2\omega_{An}^2)`.

    The zero of :func:`mode_force`: what the modes would be if the field changed
    slowly compared with every coupled :math:`\omega`. Then
    :math:`Q_A=-\lambda_A\mathcal E_A`.

    Parameters
    ----------
    binary : Binary
    R : array_like, shape (3,) or (3, N)

    Returns
    -------
    ndarray, shape (n_modes, 5) or (n_modes, 5, N)
    """
    if binary.model is not None:
        R = np.asarray(R, dtype=float)
        if R.ndim == 1:
            return static_response_nonlinear(binary, R)[0]
        return np.stack([static_response_nonlinear(binary, R[:, k])[0] for k in range(R.shape[1])], axis=-1)
    field = binary.tidal_components(R)[binary.owner]
    return -per_row(binary.coupling / (2.0 * binary.omega**2), field.ndim) * field


class StaticResponseError(ValueError):
    """The nonlinear static response does not exist on the weak-field branch (fold or no convergence)."""


def static_response_nonlinear(binary: Binary, R, steps: int = 8, tol: float = 1e-10,
                              max_iter: int = 30) -> tuple[np.ndarray, np.ndarray]:
    r"""The static mode state with the nonlinear terms: the zero of :func:`mode_force` at fixed ``R``.

    Newton's method on :math:`\omega^2u+\tfrac12c\,\mathcal E+\partial_u(V_3+V_4+\tfrac12Q_2:\mathcal E)=0`,
    continued from zero field in ``steps`` equal increments. At every increment the Hessian
    must stay positive definite: the branch connected to the undeformed star is a minimum
    of the energy at fixed orbit, and past its fold it does not exist.

    Returns ``(u, H)``: the state ``(n_modes, 5)`` and the Hessian there.

    Raises
    ------
    StaticResponseError
        If the Hessian stops being positive definite or Newton does not converge.
    """
    model = binary.model
    fields_full = binary.tidal_components(R)
    omega2 = np.repeat(binary.omega**2, 5)
    u = np.zeros((binary.n_modes, 5))
    for k in range(1, steps + 1):
        fields = fields_full * (k / steps)
        base = 0.5 * binary.coupling[:, None] * fields[binary.owner]
        for it in range(max_iter):
            res = (binary.omega**2)[:, None] * u + base + model.gradient(u) + model.field_force(u, fields)
            H = np.diag(omega2) + model.hessian(u, fields)
            du = np.linalg.solve(H, -res.ravel()).reshape(u.shape)
            u = u + du
            # Newton converges quadratically to a rounding floor of ~1e-13 relative (complex-step
            # Hessian of a 21-mode quartic); a relative step of tol is converged
            if np.abs(du).max() <= tol * max(np.abs(u).max(), 1e-300):
                break
        else:
            raise StaticResponseError(f"Newton did not converge at {k}/{steps} of the field")
        H = np.diag(omega2) + model.hessian(u, fields)
        smallest = np.linalg.eigvalsh(H)[0]
        if smallest <= 0:
            raise StaticResponseError(f"the static branch has folded at {k}/{steps} of the field "
                                      f"(smallest Hessian eigenvalue {smallest:.3e})")
    return u, H


def _static_strength(binary: Binary) -> float:
    r""":math:`C=\tfrac32(M_2^2\lambda_1+M_1^2\lambda_2)` in :math:`U_{\rm eff}=-M_1M_2/R-C/R^6`.

    Zero when the orbit feels no tide (``backreaction=False``).
    """
    if not binary.backreaction:
        return 0.0
    (m1, m2), (lam1, lam2) = binary.masses, binary.deformabilities
    return 1.5 * (m2**2 * lam1 + m1**2 * lam2)


def static_potential(binary: Binary, separation) -> np.ndarray:
    r"""Orbital potential :math:`U_{\rm eff}(R)` with the modes eliminated adiabatically.

    The potential part of :math:`H` at :math:`u=u^{\rm ad}`, :math:`p=0` (module
    docstring). In this limit :math:`E_{\rm orb}+C/R^6` is conserved, so a static
    tide cannot capture. With ``backreaction=False``, Kepler alone.

    Parameters
    ----------
    binary : Binary
    separation : float or array_like
        :math:`R=|\boldsymbol R|`, any shape (a distance, not a vector).

    Returns
    -------
    float or ndarray, shape of ``separation``
        Code energy units.
    """
    r = _separation(separation, "static_potential")
    m1, m2 = binary.masses
    return -m1 * m2 / r - _static_strength(binary) / r**6


def static_radial_force(binary: Binary, separation) -> np.ndarray:
    r"""Radial force :math:`F_R=-{\rm d}U_{\rm eff}/{\rm d}R` of the adiabatic limit.

    Equal to :math:`\mu\,\boldsymbol n\cdot` :func:`acceleration` at
    :math:`u=u^{\rm ad}`, and half the force from differentiating the interaction
    alone after substituting :math:`u^{\rm ad}` (module docstring). With
    ``backreaction=False``, Kepler alone.

    Parameters
    ----------
    binary : Binary
    separation : float or array_like
        :math:`R=|\boldsymbol R|`, any shape.

    Returns
    -------
    float or ndarray, shape of ``separation``
        Force on the reduced mass, :math:`M_\odot R_\odot/t_0^2`.
    """
    r = _separation(separation, "static_radial_force")
    m1, m2 = binary.masses
    return -m1 * m2 / r**2 - 6.0 * _static_strength(binary) / r**7

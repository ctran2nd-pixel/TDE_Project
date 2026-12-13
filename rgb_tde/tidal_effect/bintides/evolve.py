r"""Integrate the coupled orbit-mode equations and sample the solution.

:func:`evolve` hands :func:`bintides.system.rhs` to DOP853, locates three kinds
of event, samples the dense output on a uniform grid and returns a
:class:`~bintides.types.Trajectory`. It computes no energies or other
observables: those live in :mod:`bintides.diagnostics`, so a trajectory can be
saved, reloaded and re-analysed without re-integrating.

Events
------
.. math::
   g_{\rm contact} = |\boldsymbol R|-(R_1+R_2)\ \ (\text{terminal},\ \downarrow),\qquad
   g_{\rm out} = |\boldsymbol R|-R_{\rm out}\ \ (\text{terminal},\ \uparrow),\qquad
   g_{\rm peri} = \dot r=\frac{\boldsymbol R\cdot\boldsymbol V}{|\boldsymbol R|}
   \ \ (\uparrow).

Contact is the touching of the *undeformed* spheres: the model has no collision
physics, so the run stops there. The outgoing radius is optional (a capture
run stops on the way out). The direction filters mean an apocentre start
(:math:`\dot r=0`, then negative) does not count as a pericentre at
:math:`t=0`, and an outgoing radius below the start is crossed only on the way
back out. Precedence of the termination labels: contact, then outbound radius,
then time limit.

**Roundoff pericentres.** On an exactly circular orbit (:func:`bintides.initial.circular`)
:math:`\dot r` vanishes identically, so every root the solver reports is
roundoff and truncation noise, not a pericentre. Their number depends on the
tolerances. Never use them to count periods or measure apsidal advance:
:attr:`Trajectory.circular_to_rounding` says when they are noise, and
:meth:`Trajectory.summary` says so too.

The output grid
---------------
``samples`` points uniformly spaced from 0 to the *actual* end time (an event
time if one terminated the run). Two runs that stop at different times --
a coupled run and its point-mass control -- therefore have different grids:
compare them at common times, never by index. The grid does not affect the
integration or the events: those are fixed by the adaptive steps alone.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.integrate import solve_ivp

from .bodies import Binary
from .system import rhs
from .types import Events, IntegrationError, Trajectory, real

#: Keys of :attr:`Trajectory.meta` that :func:`evolve` writes itself.
RESERVED_META: tuple[str, ...] = ("label", "binary", "version")


def _validate(binary: Binary, y0, t_end, samples, rtol, atol, max_step,
              outbound_radius, label, meta) -> tuple[np.ndarray, float, float | None]:
    if not isinstance(binary, Binary):
        raise TypeError(f"evolve needs a Binary, got {type(binary).__name__}")
    y0 = np.asarray(y0, dtype=float)
    if y0.shape != (binary.layout.size,):
        raise ValueError(f"y0 must have shape ({binary.layout.size},) for "
                         f"{binary.n_modes} modes, got {y0.shape}")
    if not np.all(np.isfinite(y0)):
        raise ValueError("y0 must be finite")
    r0 = float(np.sqrt(y0[:3] @ y0[:3]))
    if r0 <= binary.contact_radius:
        raise ValueError(f"the initial separation {r0:.6g} R_sun is not outside contact "
                         f"R1 + R2 = {binary.contact_radius:.6g} R_sun")
    t_end = real(t_end, "t_end")
    if not (math.isfinite(t_end) and t_end > 0):
        raise ValueError(f"t_end must be finite and positive, got {t_end!r}")
    if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)):
        raise ValueError(f"samples must be an integer, got {samples!r}")
    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}")
    for name, value in (("rtol", rtol), ("atol", atol)):
        if not 0 < real(value, name) < 1:
            raise ValueError(f"{name} must lie in (0, 1), got {value!r}")
    if not real(max_step, "max_step") > 0:
        raise ValueError(f"max_step must be positive (inf for no cap), got {max_step!r}")
    if outbound_radius is not None:
        outbound_radius = real(outbound_radius, "outbound_radius")
        if not (math.isfinite(outbound_radius) and outbound_radius > binary.contact_radius):
            raise ValueError(
                f"outbound_radius must be finite and outside contact R1 + R2 = "
                f"{binary.contact_radius:.6g} R_sun, got {outbound_radius!r}")
    if not isinstance(label, str):
        raise ValueError(f"label must be a string, got {label!r}")
    if meta is not None:
        if not isinstance(meta, dict):
            raise ValueError(f"meta must be a dict, got {type(meta).__name__}")
        clash = sorted(set(meta) & set(RESERVED_META))
        if clash:
            raise ValueError(f"meta may not set {clash}: evolve records those itself")
        try:
            json.dumps(meta, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"meta must be strict JSON (it is saved with the run): {exc}") \
                from None
    return y0, t_end, outbound_radius


def _events(binary: Binary, outbound_radius: float | None, validity_limit: float | None = None) -> list:
    """Contact, optional outgoing radius, optional validity limit, pericentre -- pericentre always last."""
    contact_radius = binary.contact_radius

    def contact(t, y):
        x, yy, z = y[:3].tolist()
        return math.sqrt(x * x + yy * yy + z * z) - contact_radius

    contact.terminal = True
    contact.direction = -1
    events = [contact]

    if outbound_radius is not None:
        def outbound(t, y):
            x, yy, z = y[:3].tolist()
            return math.sqrt(x * x + yy * yy + z * z) - outbound_radius

        outbound.terminal = True
        outbound.direction = 1
        events.append(outbound)

    if validity_limit is not None:
        from .nonlinear import nonlinearity_ratios
        layout = binary.layout
        model, omega = binary.model, binary.omega

        def validity(t, y):
            u = y[layout.u_slice].reshape(binary.n_modes, 5)
            ratios = nonlinearity_ratios(model, omega, u)
            return validity_limit - max(ratios["eta3"].max(), ratios["eta4"].max())

        validity.terminal = True
        validity.direction = -1
        events.append(validity)

    def pericentre(t, y):
        x, yy, z, vx, vy, vz = y[:6].tolist()
        return (x * vx + yy * vy + z * vz) / math.sqrt(x * x + yy * yy + z * z)

    pericentre.terminal = False
    pericentre.direction = 1
    events.append(pericentre)
    return events


def evolve(binary: Binary, y0, t_end, *, samples: int = 2001, rtol: float = 1e-10,
           atol: float = 1e-12, max_step: float = np.inf,
           outbound_radius: float | None = None, label: str = "",
           meta: dict | None = None, validity_limit: float | None = None) -> Trajectory:
    r"""Integrate from :math:`t=0` to ``t_end`` (or a terminal event) with DOP853.

    Parameters
    ----------
    binary : Binary
    y0 : array_like, shape (size,)
        Initial state (see :mod:`bintides.initial`); must start outside contact.
    t_end : float
        Requested duration, :math:`t_0`.
    samples : int
        Points of the uniform output grid, :math:`\ge2`. Does not change the
        integration.
    rtol, atol : float
        DOP853 tolerances, each in (0, 1).
    max_step : float
        Step cap, :math:`t_0` (``inf``: none). A close pericentre passage of a
        fast-ringing star needs one: a fraction of the stellar dynamical time.
    outbound_radius : float or None
        Stop when :math:`|\boldsymbol R|` crosses this radius outward; must be
        outside contact.
    validity_limit : float or None
        With nonlinear couplings: stop (termination ``"validity_limit"``) when
        :math:`\max(|V_3|,|V_4|)/V_2` of either star exceeds this, the point where the
        truncated expansion stops being a small correction (THEORY.md II.6).
    label : str
        Free text, recorded in ``meta``.
    meta : dict or None
        Extra JSON-able metadata (e.g. how ``y0`` was built). The keys of
        :data:`RESERVED_META` are written by ``evolve`` and may not be set.

    Returns
    -------
    Trajectory
        ``t (N,)``, ``y (size, N)``; ``termination`` in
        ``{"contact", "outbound_radius", "validity_limit", "time_limit"}``; ``pericentres`` with
        each event's time and full state; ``solver`` = ``method, rtol, atol,
        max_step`` (None for inf), ``t_end, samples, outbound_radius, nfev,
        accepted_steps, seconds`` (wall time of the integration and sampling)
        ``, message``; ``meta`` = ``label``, ``binary`` (:meth:`Binary.spec`),
        ``version`` and the caller's ``meta``.

    Raises
    ------
    ValueError
        Invalid input (each message names the argument).
    IntegrationError
        The solver reported failure. An internal error, not a physical
        outcome: contact and escape are terminations, not failures.

    Notes
    -----
    DOP853 is not symplectic; :math:`H` and :math:`\boldsymbol J` drift at the
    level the tolerances allow, which :mod:`bintides.diagnostics` measures.
    Pericentre events of a circular orbit are roundoff, not pericentres (module
    docstring).
    """
    from . import __version__

    y0, t_end, outbound_radius = _validate(binary, y0, t_end, samples, rtol, atol,
                                           max_step, outbound_radius, label, meta)
    if validity_limit is not None and binary.model is None:
        raise ValueError("validity_limit needs a binary with nonlinear couplings")
    events = _events(binary, outbound_radius, validity_limit)

    started = time.perf_counter()
    solution = solve_ivp(rhs(binary), (0.0, t_end), y0, method="DOP853",
                         dense_output=True, events=events, rtol=rtol, atol=atol,
                         max_step=max_step)
    if not solution.success:
        raise IntegrationError(solution.message,
                               t=float(solution.t[-1]) if solution.t.size else None)
    t = np.linspace(0.0, solution.t[-1], samples)
    y = solution.sol(t)
    seconds = time.perf_counter() - started

    if len(solution.t_events[0]):
        termination = "contact"
    elif outbound_radius is not None and len(solution.t_events[1]):
        termination = "outbound_radius"
    elif validity_limit is not None and len(solution.t_events[-2]):
        termination = "validity_limit"
    else:
        termination = "time_limit"
    size = binary.layout.size
    pericentres = Events(solution.t_events[-1],
                         np.asarray(solution.y_events[-1], dtype=float).reshape(-1, size).T)

    solver = {
        "method": "DOP853",
        "rtol": float(rtol),
        "atol": float(atol),
        "max_step": float(max_step) if math.isfinite(max_step) else None,
        "t_end": t_end,
        "samples": int(samples),
        "outbound_radius": outbound_radius,
        "nfev": int(solution.nfev),
        "accepted_steps": int(solution.t.size - 1),
        "seconds": seconds,
        "message": str(solution.message),
    }
    if validity_limit is not None:
        solver["validity_limit"] = float(validity_limit)
    record = {"label": label, "binary": binary.spec(), "version": __version__}
    record.update(meta or {})
    return Trajectory(t=t, y=y, layout=binary.layout, termination=termination,
                      pericentres=pericentres, solver=solver, meta=record)

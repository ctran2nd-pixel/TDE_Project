r"""Shared types and conventions: the state layout, a trajectory, typed outcomes.

No physics lives here. Keeping the containers -- and the three argument checks
every module needs (:func:`real`, :func:`check_modes`, :func:`per_row`) -- in
one small module is what lets the dynamics and the observables be written
against the same objects without importing each other.

The state vector
----------------
The ODE state is one flat vector, in the order of the original code,

.. math:: y = (\boldsymbol R[3],\ \boldsymbol V[3],\
          u[n_{\rm modes},5],\ p[n_{\rm modes},5]),

of length :math:`6+10\,n_{\rm modes}`, with body 1's modes before body 2's.
:class:`StateLayout` is the only code that knows these offsets; everything else
calls :meth:`StateLayout.pack` / :meth:`StateLayout.unpack`. A sampled
trajectory stacks states as columns, ``y`` of shape ``(size, N)``, so time is on
the last axis as everywhere in pertde.

Outcomes
--------
Following pertde's ``NoDisruption``: **a physical outcome gets a typed result
or a typed exception; an internal error crashes.** Stopping at contact or at
an outgoing radius is a physical outcome, recorded in
:attr:`Trajectory.termination`. A circular orbit that does not exist below the
first tidal resonance is a physical outcome, :class:`NoCircularOrbit`. A solver
that fails is not physics, :class:`IntegrationError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The ways an integration can end. ``contact``: the undeformed surfaces touch,
#: :math:`R=R_1+R_2`. ``outbound_radius``: an outgoing separation was reached.
TERMINATIONS: tuple[str, ...] = ("time_limit", "contact", "outbound_radius", "validity_limit")

#: An orbit with :math:`\max|\dot r|` at most this fraction of :math:`\max|V|`
#: is circular to rounding: its pericentre events are not pericentres.
CIRCULAR_TOLERANCE = 1e-9


def real(value, name: str, *, finite: bool = False) -> float:
    """``value`` as a float, or ``ValueError`` naming the argument (a bool is not a number)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if finite and not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def check_modes(a, n_modes: int, what: str, name: str = "u",
                tail: tuple | None = None) -> np.ndarray:
    """``a`` as a float array of shape ``(n_modes, 5) + tail`` (any tail if ``None``)."""
    a = np.asarray(a, dtype=float)
    ok = a.ndim >= 2 and a.shape[:2] == (n_modes, 5)
    if not ok or (tail is not None and a.shape[2:] != tuple(tail)):
        want = f"({n_modes}, 5{'[, N]' if tail is None else ''.join(f', {n}' for n in tail)})"
        raise ValueError(f"{what}: {name} has shape {a.shape}, expected {want}")
    return a


def per_row(values, ndim: int) -> np.ndarray:
    """A vector ``(k,)`` reshaped to ``(k, 1, ...)``, to scale the rows of a ``ndim``-array."""
    values = np.asarray(values)
    return values.reshape((values.size,) + (1,) * (ndim - 1))


@dataclass(frozen=True)
class StateLayout:
    r"""Offsets of :math:`(\boldsymbol R,\boldsymbol V,u,p)` in the flat state.

    Parameters
    ----------
    n_modes : int
        Total number of radial modes over both bodies. Each carries five STF
        components in ``u`` and five in ``p``.
    """

    n_modes: int
    size: int = field(init=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.n_modes, (int, np.integer)) or isinstance(self.n_modes, bool)
                or self.n_modes < 0):
            raise ValueError(f"n_modes must be a non-negative integer, got {self.n_modes!r}")
        object.__setattr__(self, "n_modes", int(self.n_modes))
        object.__setattr__(self, "size", 6 + 10 * self.n_modes)

    @property
    def R_slice(self) -> slice:
        return slice(0, 3)

    @property
    def V_slice(self) -> slice:
        return slice(3, 6)

    @property
    def u_slice(self) -> slice:
        return slice(6, 6 + 5 * self.n_modes)

    @property
    def p_slice(self) -> slice:
        return slice(6 + 5 * self.n_modes, self.size)

    def pack(self, R, V, u, p) -> np.ndarray:
        """Flatten one or many states into the solver layout.

        Parameters
        ----------
        R, V : array_like, shape (3,) or (3, N)
        u, p : array_like, shape (n_modes, 5) or (n_modes, 5, N)

        Returns
        -------
        ndarray, shape (size,) or (size, N)
        """
        R, V, u, p = (np.asarray(a, dtype=float) for a in (R, V, u, p))
        tail = R.shape[1:]
        if R.ndim not in (1, 2) or R.shape[0] != 3:
            raise ValueError(f"pack: R must be (3,) or (3, N), got {R.shape}")
        want = {"V": (3,) + tail, "u": (self.n_modes, 5) + tail,
                "p": (self.n_modes, 5) + tail}
        for name, arr in (("V", V), ("u", u), ("p", p)):
            if arr.shape != want[name]:
                raise ValueError(
                    f"pack: {name} has shape {arr.shape}, expected {want[name]}")
        modes = (5 * self.n_modes,) + tail
        return np.concatenate((R, V, u.reshape(modes), p.reshape(modes)), axis=0)

    def unpack(self, y) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split a flat state into views ``(R, V, u, p)``.

        Parameters
        ----------
        y : array_like, shape (size,) or (size, N)

        Returns
        -------
        R, V : ndarray, shape (3,) or (3, N)
        u, p : ndarray, shape (n_modes, 5) or (n_modes, 5, N)
            Views into ``y`` when ``y`` is a contiguous array.
        """
        y = np.asarray(y)
        if y.ndim not in (1, 2) or y.shape[0] != self.size:
            raise ValueError(
                f"unpack: expected shape ({self.size},) or ({self.size}, N) for "
                f"n_modes={self.n_modes}, got {y.shape}")
        tail = y.shape[1:]
        modes = (self.n_modes, 5) + tail
        return (y[self.R_slice], y[self.V_slice],
                y[self.u_slice].reshape(modes), y[self.p_slice].reshape(modes))


@dataclass(frozen=True)
class Events:
    """Times and full states at which an event function crossed zero.

    Attributes
    ----------
    times : ndarray, shape (k,)
    states : ndarray, shape (size, k)
        One column per event, in the :class:`StateLayout` order.
    """

    times: np.ndarray
    states: np.ndarray

    def __post_init__(self) -> None:
        times = np.asarray(self.times, dtype=float).reshape(-1)
        states = np.asarray(self.states, dtype=float)
        if states.size == 0 and states.ndim < 2:
            states = states.reshape(0, 0)
        if states.ndim != 2 or states.shape[1] != times.size:
            raise ValueError(
                f"Events.states has shape {states.shape}, expected (size, {times.size})")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "states", states)

    def __len__(self) -> int:
        return int(self.times.size)

    @classmethod
    def empty(cls, size: int) -> Events:
        """No events, for a state of length ``size``."""
        return cls(np.zeros(0), np.zeros((size, 0)))


@dataclass(frozen=True)
class Trajectory:
    r"""A sampled solution of the coupled orbit-mode equations.

    Produced by :func:`bintides.evolve.evolve`. Holds states only; energies and
    the other observables are computed from it by :mod:`bintides.diagnostics`,
    so a saved trajectory can be re-analysed without re-integrating.

    Attributes
    ----------
    t : ndarray, shape (N,)
        Sample times, code units, strictly increasing (a uniform grid from the
        dense output).
    y : ndarray, shape (size, N)
        States in the :class:`StateLayout` order, time on the last axis.
    layout : StateLayout
    termination : str
        One of :data:`TERMINATIONS`.
    pericentres : Events
        Roots of :math:`\dot r` crossing upward. On an orbit that is
        :attr:`circular_to_rounding` they are roundoff, not pericentres.
    solver : dict
        ``method, rtol, atol, max_step, nfev, accepted_steps, seconds``.
    meta : dict
        ``label``, ``binary`` (:meth:`Binary.spec`), the initial-condition
        description and the package ``version`` -- the inputs travel with the
        result.
    """

    t: np.ndarray
    y: np.ndarray
    layout: StateLayout
    termination: str
    pericentres: Events
    solver: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float)
        y = np.asarray(self.y, dtype=float)
        if t.ndim != 1 or t.size < 1:
            raise ValueError(f"Trajectory.t must be a non-empty 1D array, got {t.shape}")
        if y.shape != (self.layout.size, t.size):
            raise ValueError(
                f"Trajectory.y has shape {y.shape}, expected "
                f"({self.layout.size}, {t.size})")
        if t.size > 1 and not np.all(np.diff(t) > 0):
            raise ValueError("Trajectory.t must be strictly increasing")
        if self.termination not in TERMINATIONS:
            raise ValueError(
                f"unknown termination {self.termination!r}; expected one of {TERMINATIONS}")
        if len(self.pericentres) and self.pericentres.states.shape[0] != self.layout.size:
            raise ValueError(
                f"pericentre states have {self.pericentres.states.shape[0]} rows, "
                f"expected {self.layout.size}")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "y", y)

    @property
    def N(self) -> int:
        """Number of samples."""
        return int(self.t.size)

    @property
    def R(self) -> np.ndarray:
        """Relative position, shape ``(3, N)``."""
        return self.layout.unpack(self.y)[0]

    @property
    def V(self) -> np.ndarray:
        """Relative velocity, shape ``(3, N)``."""
        return self.layout.unpack(self.y)[1]

    @property
    def u(self) -> np.ndarray:
        """Canonical mode coordinates, shape ``(n_modes, 5, N)``."""
        return self.layout.unpack(self.y)[2]

    @property
    def p(self) -> np.ndarray:
        """Canonical mode momenta, shape ``(n_modes, 5, N)``."""
        return self.layout.unpack(self.y)[3]

    @property
    def separation(self) -> np.ndarray:
        """:math:`|\\boldsymbol R|`, shape ``(N,)``."""
        return np.sqrt(np.sum(self.R**2, axis=0))

    @property
    def circular_to_rounding(self) -> bool:
        r""":math:`\max|\dot r|\le` :data:`CIRCULAR_TOLERANCE` :math:`\max|V|`.

        Then :math:`\dot r\equiv0` up to rounding and every pericentre event is a
        roundoff root: it counts no period and defines no apsidal advance.
        """
        R, V = self.R, self.V
        radial = np.sum(R * V, axis=0) / self.separation
        return bool(np.max(np.abs(radial)) <= CIRCULAR_TOLERANCE
                    * np.max(np.sqrt(np.sum(V * V, axis=0))))

    def summary(self) -> str:
        r = self.separation
        peri = f"{len(self.pericentres)}"
        if len(self.pericentres) and self.circular_to_rounding:
            peri += " (roundoff roots of rdot on a circular orbit, not pericentres)"
        lines = [
            f"trajectory    : {self.meta.get('label', '') or '(unlabelled)'}",
            f"samples       : N={self.N}, t in [{self.t[0]:.6g}, {self.t[-1]:.6g}] t0",
            f"modes         : {self.layout.n_modes} radial (state size {self.layout.size})",
            f"termination   : {self.termination}",
            f"separation    : {r.min():.6g} to {r.max():.6g} R_sun (sampled)",
            f"pericentres   : {peri}",
        ]
        if self.solver:
            lines.append(
                f"solver        : {self.solver.get('method', '?')}, "
                f"rtol={self.solver.get('rtol')}, atol={self.solver.get('atol')}, "
                f"nfev={self.solver.get('nfev')}")
        return "\n".join(lines)


class NoCircularOrbit(ValueError):
    r"""No periodic circular solution exists on the weak-tide branch.

    A physical outcome, not a bug: the force-balance residual has no root
    between the Kepler rate and the first coupled resonance
    :math:`2\Omega=\omega_{An}` (THEORY.md, "Bound and circular initial data").

    Attributes
    ----------
    separation : float
        The requested separation, code units.
    kepler_frequency : float
        :math:`\sqrt{M_{\rm tot}/R^3}`, code units.
    reason : str
        Which condition failed.
    """

    def __init__(self, separation: float, kepler_frequency: float, reason: str):
        self.separation = float(separation)
        self.kepler_frequency = float(kepler_frequency)
        self.reason = str(reason)
        super().__init__(
            f"no weak-tide circular orbit at R = {self.separation:.6g} R_sun "
            f"(Omega_Kepler = {self.kepler_frequency:.6g}/t0): {self.reason}")


class IntegrationError(RuntimeError):
    """The ODE solver failed. An internal error, never a physical outcome.

    Attributes
    ----------
    message : str
        The solver's own message.
    t : float or None
        The last time reached, when known.
    """

    def __init__(self, message: str, t: float | None = None):
        self.message = str(message)
        self.t = None if t is None else float(t)
        where = "" if t is None else f" at t = {self.t:.6g} t0"
        super().__init__(f"integration failed{where}: {self.message}")

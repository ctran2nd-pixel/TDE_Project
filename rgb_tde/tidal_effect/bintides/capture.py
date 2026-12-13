r"""First-passage tidal capture: classify the outgoing state of an encounter.

Two stars start unbound on an incoming orbit with quiet modes
(:func:`bintides.initial.encounter`) and are integrated until they recede past
an outbound radius :math:`R_{\rm out}`. If the pericentre passage put enough
energy into the modes, the outgoing orbit is bound.

The criterion
-------------
At the last sample (THEORY.md, "Incoming encounters and finite-radius capture"),

.. math::
   E_{\rm orb,out} < -\bigl(|E_{\rm int,out}| + 10\max_t|H(t)-H(0)|\bigr),

and the run must have stopped *at the outbound radius*. Both margins matter: at
finite separation part of the energy is still in the interaction, and a
negative orbital energy smaller than the integration error is no evidence.

The phase-independent endpoint bound
------------------------------------
The outgoing interaction depends on the mode phases. At fixed per-body mode
energy, Cauchy--Schwarz on :math:`\omega u` and :math:`c\,\mathcal E/(2\omega)`
with :math:`\|\mathcal E_A\|^2=6M_B^2/R^6` gives (audit 45)

.. math::
   |E_{\rm int}| \le B_{\rm out}
   = \sum_A\sqrt{\frac{6M_B^2}{R_{\rm out}^6}\,\lambda_A\,E_{{\rm modes},A}},

so over all endpoint phases at the same :math:`H` and mode energies the orbital
energy is at most :math:`E_{\rm orb}+E_{\rm int}+B_{\rm out}+10\max|\Delta H|`.
When that is negative the label cannot be reversed by the phases.

What it is not
--------------
The model has no damping: a later pericentre can give mode energy back. A
capture here is *first-passage* binding in the conservative linear model, and
the inferred period is a point-mass inference from the outgoing elements, not a
simulated return. :attr:`CaptureResult.permanent` is always ``False``.

Design note
-----------
A capture is a physical outcome, so it is a typed result, never an exception;
:attr:`CaptureResult.reason` says in words why the label is what it is. A
request that cannot be answered -- no backreaction (the orbit is prescribed and
:math:`E_{\rm orb}` cannot change), an outbound radius that does not match the
trajectory -- raises ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodies import Binary
from .diagnostics import conservation, energies, osculating_elements
from .types import Trajectory

#: Multiple of the measured energy drift used as the numerical margin.
ERROR_MARGIN_FACTOR = 10.0

#: Relative mismatch tolerated between the final separation and ``outbound_radius``.
RADIUS_RTOL = 1e-6


@dataclass(frozen=True)
class CaptureResult:
    r"""Outcome of one encounter at its last sample. Code units throughout.

    Attributes
    ----------
    captured : bool
        First-passage capture by the criterion of the module docstring.
    reached_outbound : bool
        The run stopped at the outbound radius.
    termination : str
        The trajectory's :attr:`Trajectory.termination`.
    outbound_radius, separation_out : float
        Requested :math:`R_{\rm out}` and the final :math:`|\boldsymbol R|`.
    E_orb_in, E_orb_out : float
        Orbital energy at the first and last sample.
    E_int_out : float
    E_modes_out : ndarray, shape (2,)
        Per body. Includes the instantaneous response at :math:`R_{\rm out}`.
    energy_error : float
        :math:`\max_t|H(t)-H(0)|` over the samples.
    numerical_margin : float
        :math:`10\times` ``energy_error``.
    margin : float
        :math:`-E_{\rm orb,out}-|E_{\rm int,out}|-` ``numerical_margin``:
        positive iff the energy criterion holds.
    endpoint_bound : float
        :math:`B_{\rm out}`, at the final separation.
    endpoint_upper_bound : float
        :math:`E_{\rm orb,out}+E_{\rm int,out}+B_{\rm out}+` ``numerical_margin``.
    phase_robust : bool
        Reached the outbound radius and ``endpoint_upper_bound < 0``.
    a_out, e_out, period_out, apocentre_out : float
        Outgoing osculating elements; ``a``, period and apocentre are ``nan``
        unless :math:`E_{\rm orb,out}<0`.
    reason : str
        Why the label is what it is.
    """

    captured: bool
    reached_outbound: bool
    termination: str
    outbound_radius: float
    separation_out: float
    E_orb_in: float
    E_orb_out: float
    E_int_out: float
    E_modes_out: np.ndarray
    energy_error: float
    numerical_margin: float
    margin: float
    endpoint_bound: float
    endpoint_upper_bound: float
    phase_robust: bool
    a_out: float
    e_out: float
    period_out: float
    apocentre_out: float
    reason: str

    @property
    def permanent(self) -> bool:
        """Always ``False``: a conservative run cannot establish permanent capture."""
        return False

    @property
    def phase_ratio(self) -> float:
        r""":math:`|E_{\rm orb,out}|/B_{\rm out}` (4229.7 for the default capture)."""
        return abs(self.E_orb_out) / self.endpoint_bound if self.endpoint_bound else np.inf

    def summary(self) -> str:
        lines = [
            f"capture       : {'YES (first passage)' if self.captured else 'no'}",
            f"reason        : {self.reason}",
            f"termination   : {self.termination} at R = {self.separation_out:.6g} R_sun "
            f"(R_out = {self.outbound_radius:.6g})",
            f"E_orb in/out  : {self.E_orb_in:+.6e} -> {self.E_orb_out:+.6e}",
            f"E_modes out   : {self.E_modes_out[0]:.6e}, {self.E_modes_out[1]:.6e}",
            f"E_int out     : {self.E_int_out:+.3e}  (phase bound {self.endpoint_bound:.3e})",
            f"margin        : {self.margin:+.6e}  (numerical {self.numerical_margin:.1e})",
            f"phase robust  : {self.phase_robust}  "
            f"(upper bound {self.endpoint_upper_bound:+.6e})",
        ]
        if self.E_orb_out < 0:
            lines.append(f"outgoing orbit: a = {self.a_out:.6g} R_sun, e = {self.e_out:.10f}, "
                         f"P = {self.period_out:.6g} t0 (inferred, not simulated)")
        return "\n".join(lines)

    def metadata(self, binary: Binary) -> dict:
        r"""The original capture example's metadata keys, from this result.

        Lengths are in units of body 1's radius and energies of
        :math:`E_\star=GM_1^2/R_1`, as the original example reported them. The original
        ``energy_transferred_to_modes_joule`` was the final total mode energy
        (including the instantaneous response at :math:`R_{\rm out}`), so it is
        reported under the honest name ``final_mode_energy_joule``. The
        osculating keys are present only when :math:`E_{\rm orb,out}<0`.
        Strict JSON.
        """
        units = binary.units
        R1 = binary.radii[0]
        stellar_energy = binary.body1.energy_scale
        out = {
            "first_pass_capture": bool(self.captured),
            "capture_reason": self.reason,
            "capture_energy_margin_with_interaction_and_error": float(self.margin),
            "permanent_capture_established": False,
            "outgoing_interaction_phase_bound": float(self.endpoint_bound),
            "endpoint_orbital_energy_upper_bound": float(self.endpoint_upper_bound),
            "endpoint_phase_robust_binding": bool(self.phase_robust),
            "endpoint_phase_bound_note": (
                "Upper bound at fixed per-star outgoing mode energies and separation, "
                "not necessarily attainable by phases and not a bound on future energy "
                "exchange."),
            "E_orb_initial_in_stellar_units": float(self.E_orb_in / stellar_energy),
            "E_orb_final_in_stellar_units": float(self.E_orb_out / stellar_energy),
            "final_mode_energy_joule": float(units.to_si(np.sum(self.E_modes_out), "energy")),
        }
        if self.E_orb_out < 0:
            out.update({
                "outgoing_osculating_a_over_Rstar1": float(self.a_out / R1),
                "outgoing_osculating_e": float(self.e_out),
                "inferred_Kepler_return_period_days": float(units.to_days(self.period_out)),
                "inferred_apocenter_over_Rstar1": float(self.apocentre_out / R1),
                "return_period_note": ("Point-mass inference from outgoing elements, "
                                       "not a simulated return."),
            })
        return out


def outbound_bound(binary: Binary, separation: float, E_modes) -> float:
    r"""The phase-independent bound on :math:`|E_{\rm int}|` at fixed per-body mode energy.

    :math:`B=\sum_A\sqrt{6M_B^2\lambda_AE_{{\rm modes},A}}/R^3` (module docstring).

    Parameters
    ----------
    binary : Binary
    separation : float
        :math:`R`, code units.
    E_modes : array_like, shape (2,)
        Per-body mode energies.
    """
    if binary.model is not None:
        # with V3 + V4 the mode energy no longer bounds |Q| (the potential is not a sum of
        # squares), so the phase-independent bound is not certified: refuse rather than guess
        raise NotImplementedError("outbound_bound is certified for the linear stellar model only")
    E_modes = np.asarray(E_modes, dtype=float)
    if E_modes.shape != (2,) or np.any(E_modes < 0):
        raise ValueError(f"E_modes must be two non-negative energies, got {E_modes}")
    if not (np.isfinite(separation) and separation > 0):
        raise ValueError(f"separation must be finite and positive, got {separation!r}")
    companion = binary.masses[::-1]
    return float(np.sum(np.sqrt(6.0 * companion**2 * binary.deformabilities * E_modes))
                 / separation**3)


def classify(binary: Binary, traj: Trajectory,
             outbound_radius: float | None = None) -> CaptureResult:
    r"""Classify the outgoing state of an encounter.

    Parameters
    ----------
    binary : Binary
        The binary the trajectory was integrated with; needs the backreaction.
    traj : Trajectory
        Ideally from :func:`bintides.evolve.evolve` with
        ``outbound_radius=outbound_radius``.
    outbound_radius : float, optional
        :math:`R_{\rm out}`, code units, outside contact. Default: the value
        recorded in ``traj.solver["outbound_radius"]``.

    Returns
    -------
    CaptureResult
        Never raises for a physical outcome: contact, the time limit, an
        unbound or marginally bound exit are all results with a ``reason``.

    Raises
    ------
    ValueError
        If ``binary.backreaction`` is off; ``outbound_radius`` is missing, not
        outside contact, or differs from the one the trajectory records; or the
        trajectory stopped at the outbound radius but its final separation
        differs from ``outbound_radius``.
    """
    if not isinstance(traj, Trajectory):
        raise TypeError(f"classify needs a Trajectory, got {type(traj).__name__}")
    if not binary.backreaction:
        raise ValueError("capture needs the orbital backreaction: with backreaction=False "
                         "the orbit is prescribed and E_orb never changes")
    recorded = traj.solver.get("outbound_radius")
    if outbound_radius is None:
        if recorded is None:
            raise ValueError("no outbound_radius given and none recorded in traj.solver")
        outbound_radius = recorded
    elif recorded is not None and not np.isclose(outbound_radius, recorded, rtol=1e-12, atol=0):
        raise ValueError(f"outbound_radius {outbound_radius!r} differs from the "
                         f"{recorded!r} the trajectory was integrated with")
    if not (np.isfinite(outbound_radius) and outbound_radius > binary.contact_radius):
        raise ValueError(f"outbound_radius must be finite and outside contact "
                         f"({binary.contact_radius:.6g}), got {outbound_radius!r}")
    outbound_radius = float(outbound_radius)
    y_out = traj.y[:, -1]
    R_out, V_out = binary.layout.unpack(y_out)[:2]
    r_out = float(np.sqrt(R_out @ R_out))
    reached = traj.termination == "outbound_radius"
    if reached and abs(r_out - outbound_radius) > RADIUS_RTOL * outbound_radius:
        raise ValueError(f"the trajectory stopped at R = {r_out:.10g}, not at the requested "
                         f"outbound radius {outbound_radius:.10g}")

    first = energies(binary, traj.y[:, 0])
    last = energies(binary, y_out)
    energy_error = conservation(binary, traj).energy_error
    numerical = ERROR_MARGIN_FACTOR * energy_error
    E_orb, E_int = float(last.E_orb), float(last.E_int)
    E_modes = np.array(last.E_modes, dtype=float)
    margin = -E_orb - abs(E_int) - numerical
    bound = outbound_bound(binary, r_out, E_modes)
    upper = E_orb + E_int + bound + numerical
    elements = osculating_elements(binary, R_out, V_out)
    captured = bool(reached and margin > 0)

    if traj.termination == "contact":
        reason = (f"the undeformed surfaces touched (R = {r_out:.6g} R_sun): the encounter "
                  "has no outgoing state in this model")
    elif not reached:
        reason = (f"the time limit came first, at R = {r_out:.6g} R_sun < R_out = "
                  f"{outbound_radius:.6g}: no outgoing state to classify")
    elif captured:
        reason = (f"outgoing E_orb = {E_orb:.6e} is below -(|E_int| + 10 max|dH|) by "
                  f"{margin:.3e}" + ("; robust to every endpoint mode phase"
                                     if upper < 0 else
                                     "; but not robust to the endpoint mode phases"))
    elif E_orb >= 0:
        reason = f"outgoing E_orb = {E_orb:+.6e} >= 0: the stars escape after this passage"
    else:
        reason = (f"outgoing E_orb = {E_orb:.6e} < 0 but within the margin "
                  f"|E_int| + 10 max|dH| = {abs(E_int) + numerical:.3e}: not resolved")

    return CaptureResult(
        captured=captured, reached_outbound=reached, termination=traj.termination,
        outbound_radius=outbound_radius, separation_out=r_out,
        E_orb_in=float(first.E_orb), E_orb_out=E_orb, E_int_out=E_int,
        E_modes_out=E_modes, energy_error=energy_error, numerical_margin=numerical,
        margin=float(margin), endpoint_bound=bound, endpoint_upper_bound=float(upper),
        phase_robust=bool(reached and upper < 0),
        a_out=float(elements["semimajor_axis"]), e_out=float(elements["eccentricity"]),
        period_out=float(elements["period"]), apocentre_out=float(elements["apocentre"]),
        reason=reason)

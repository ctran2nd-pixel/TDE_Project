r"""The disruption criterion, and the exception that makes scans possible.

The star is declared disrupted at the first time its stored tidal energy reaches
a fixed fraction of its binding energy,

.. math:: E_Q(\tau_{\rm TDE}) = \gamma\,|U| .

Being explicit about the status of this: it is a modelling choice, not a derived
result. Linear perturbation theory has no notion of its own breakdown, so
something has to mark it, and :math:`\gamma` is calibrated once per stellar mass
against hydrodynamical simulations. It is the only place simulation input enters
the model, and anyone reporting results from it should say so.

Why survival is an exception type
---------------------------------
Beyond a critical pericentre the threshold is never reached: the star survives.
That is a physical outcome. The published code raises a bare ``RuntimeError``
from inside ``__init__``, with two consequences -- the object cannot be built at
all, so the tidal field of a non-disrupting encounter cannot even be inspected;
and a parameter scan halts on the first surviving star instead of recording it.

Here it is :class:`NoDisruption`, carrying the numbers needed to decide what to
do next. **A physical outcome deserves a typed exception; an internal error
deserves a crash.** If a caller cannot tell them apart from the type, neither can
a scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class NoDisruption(Exception):
    """The tidal energy never reaches the disruption threshold: the star survives.

    Attributes
    ----------
    peak : float
        The maximum of :math:`E_Q` attained.
    threshold : float
        The value :math:`\\gamma|U|` it had to reach.
    ratio : float
        ``peak / threshold``; how close the encounter came. Useful for bracketing
        the critical pericentre in a scan without a second run.
    """

    def __init__(self, peak: float, threshold: float, detail: str = ""):
        self.peak = float(peak)
        self.threshold = float(threshold)
        self.ratio = float(peak / threshold) if threshold else float("nan")
        msg = (f"tidal energy peaks at {peak:.6g}, threshold {threshold:.6g} "
               f"(ratio {self.ratio:.4f}): the star survives this encounter")
        if detail:
            msg += f"; {detail}"
        super().__init__(msg)


@dataclass(frozen=True)
class Disruption:
    r"""Where and when the star is destroyed. The entire output of stage one.

    Attributes
    ----------
    tau : float
        Interpolated crossing time. Negative means before pericentre.
    index : int
        First sample above threshold, so the crossing lies in
        ``[index-1, index]``.
    R, Phi, Psi : float
        Orbital radius, azimuth and bulge angle at the crossing.
    threshold : float
        :math:`\gamma|U|` in black hole units.
    """

    tau: float
    index: int
    R: float
    Phi: float
    Psi: float
    threshold: float

    def summary(self) -> str:
        return "\n".join([
            f"tau_TDE       : {self.tau:.6g}",
            f"R_TDE         : {self.R:.6f} GM/c^2",
            f"Phi_TDE       : {self.Phi:.6f}",
            f"threshold     : {self.threshold:.6e}",
        ])


def threshold_energy(star, units, gamma: float) -> float:
    r"""Return :math:`\gamma|U|` in black hole units.

    :math:`|U|` is stored in stellar units (:math:`GM_\star^2/R_\star`), so this
    is one documented conversion rather than the inline
    ``gamma * U * mass_ratio**2 / Rstar`` that appears in the published code.
    """
    return float(units.stellar_to_bh(gamma * star.U_bind, "energy"))


def find_disruption(orbit, E_tidal: np.ndarray, threshold: float) -> Disruption:
    """Locate the first crossing of the disruption threshold.

    Raises
    ------
    NoDisruption
        If the threshold is never reached, or is already exceeded at the first
        sample -- which means the grid starts too close to pericentre for the
        star to have been unperturbed there, and is a setup error rather than a
        physical result.
    """
    above = np.flatnonzero(E_tidal > threshold)
    if above.size == 0:
        raise NoDisruption(float(E_tidal.max()), threshold)
    i = int(above[0])
    if i == 0:
        raise NoDisruption(
            float(E_tidal.max()), threshold,
            "threshold already exceeded at the first sample: the time grid "
            "starts too close to pericentre, so the star was never unperturbed. "
            "Increase N or the span factor.")

    e0, e1 = E_tidal[i - 1], E_tidal[i]
    frac = (threshold - e0) / (e1 - e0)
    tau = float(orbit.tau[i - 1] + frac * (orbit.tau[i] - orbit.tau[i - 1]))
    return Disruption(
        tau=tau,
        index=i,
        R=float(np.interp(tau, orbit.tau, orbit.R)),
        Phi=float(np.interp(tau, orbit.tau, orbit.Phi)),
        Psi=float(np.interp(tau, orbit.tau, orbit.Psi)),
        threshold=float(threshold),
    )

r"""Second order of the energy functional: the stiffness matrix and the mode gate.

For eigenmodes the second variation of :math:`\mathcal V` must reproduce the
harmonic potential of Part I, :math:`K_{2,nm}=\omega_n^2\delta_{nm}`. Two
evaluations are compared with it (THEORY.md II.11):

* the **functional** form -- the order-2 terms of exactly the expansion used at
  orders 3 and 4 (:mod:`.local` + :mod:`.poisson`), which involves only
  :math:`\rho_0, p_0, \Gamma_1, g` and the mode functions. Its deviation from
  :math:`\omega^2` detects inconsistency among those inputs or their numerical
  representation;
* the **variational** (Rayleigh) form :math:`\int[p'^2/\Gamma_1p_0+\rho_0N^2f^2]
  +\int\delta\rho\,\Phi'+R^2\rho_0g f^2|_R` plus the corresponding internal
  material-interface terms, with GYRE's :math:`N^2=gA_s/r`. It is stationary
  at eigenmodes and uses the buoyancy the modes were computed with, so it
  checks normalisation, the potential and the units.

The structural-buoyancy contribution to their difference is
:math:`\int\rho_0(g/r)(A_s^{\rm struct}-A_s)f_nf_m\,r^2dr`, where
:math:`A_s^{\rm struct}=-V/\Gamma_1-d\ln\rho_0/d\ln r` is the buoyancy of the
density profile itself (:func:`buoyancy_mismatch`).  It is a diagnostic
contribution, not a complete discrete identity: pressure compatibility and
the independently Hermite-interpolated enclosed-mass profile can contribute
as well.  MESA computes :math:`A_s` from EOS gradients instead, and it can
differ from the density-profile value by about 1% in a main-sequence core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import local, poisson
from .profiles import ModeDerivatives, ModeFunctions
from .radial import RadialData, refine


def functional_stiffness(data: RadialData, sol: poisson.GravitySolution) -> dict:
    """Order-2 couplings ``{part: K}`` of the functional form (parts of :func:`.local.radial_weights`
    plus ``self_gravity``)."""
    parts = local.local_couplings(2, data)
    parts["self_gravity"] = poisson.gravity_couplings(2, data, sol)
    return parts


def variational_stiffness(data: RadialData, sol: poisson.GravitySolution) -> np.ndarray:
    """The Rayleigh form with GYRE's buoyancy (module docstring)."""
    r, rho, g = data.r, data.rho, data.gravity
    w2 = (data.omega**2)[:, None]
    p_euler = rho * (w2 * r * data.h - sol.phi[0])
    N2 = g * data.As / r
    K = (np.einsum("r,nr,mr->nm", data.w / (data.gamma1 * data.pressure), p_euler, p_euler)
         + np.einsum("r,nr,mr->nm", data.w * rho * N2, data.f, data.f))
    R = data.surface["R"]
    fR = data.surface["factors"][2, :, 0] * R
    # ``refine`` records M_r(R)/R^2 from the equilibrium model.  Hand-built
    # RadialData used by analytic tests may omit it, in which case the
    # quadrature density integral is an explicitly approximate fallback.
    gR = data.surface.get("gravity", poisson_surface_gravity(data))
    K += R**2 * data.surface["rho"] * gR * np.outer(fR, fR)
    K += interface_stiffness(data)
    return K + poisson.gravity_couplings(2, data, sol)


def interface_stiffness(data: RadialData) -> np.ndarray:
    r"""Distributional buoyancy energy at density interfaces.

    Across a material interface, the density has a step and the Rayleigh
    term :math:`\rho_0 N^2 f_n f_m r^2` consequently has the finite
    contribution

    .. math::

       r_i^2 g_i\left(\rho_{\rm inner} f_{n,-}f_{m,-}
                       -\rho_{\rm outer} f_{n,+}f_{m,+}\right).

    ``refine`` omits zero-width intervals from its quadrature, so it records
    the two material-side values separately in :class:`RadialData` and this
    routine adds them explicitly.  The term is part of the variational
    diagnostic only; it does not modify the independent functional form or
    the Poisson solve used for coefficient matching.
    """
    K = np.zeros((data.n_modes, data.n_modes))
    for interface in data.interfaces:
        prefactor = interface["r"]**2 * interface["gravity"]
        K += prefactor * (
            interface["rho_inner"] * np.outer(interface["f_inner"], interface["f_inner"])
            - interface["rho_outer"] * np.outer(interface["f_outer"], interface["f_outer"]))
    return K


def poisson_surface_gravity(data: RadialData) -> float:
    """Quadrature fallback for ``g(R)=M/R^2`` when ``surface['gravity']`` is absent."""
    return float(np.sum(data.w * 4 * np.pi * data.rho) / data.surface["R"]**2)


def buoyancy_mismatch(modes: ModeFunctions, derivs: ModeDerivatives, points: int = 4) -> np.ndarray:
    r"""The structural-buoyancy contribution to functional minus Rayleigh stiffness.

    This smooth-segment diagnostic deliberately excludes density-interface
    delta terms, which are supplied directly by :func:`interface_stiffness`.
    It is not a complete predictor of the discrete functional--variational
    mismatch; see the module documentation.
    """
    data = refine(modes, derivs, "gauss", points, drho="structural")
    As_struct = -data.rho * data.gravity * data.r / (data.pressure * data.gamma1) - data.r * data.drho / data.rho
    return np.einsum("r,nr,mr->nm", data.w * data.rho * data.gravity / data.r * (As_struct - data.As),
                     data.f, data.f)


@dataclass(frozen=True)
class GateReport:
    """Per mode: ``K_nn / omega_n^2 - 1`` for both forms, the predicted mismatch, the worst
    normalised off-diagonal of the functional form, and the stiffness matrices."""

    n_pg: np.ndarray
    functional_error: np.ndarray
    variational_error: np.ndarray
    predicted_mismatch: np.ndarray
    offdiagonal_error: np.ndarray
    functional: np.ndarray
    variational: np.ndarray

    def passed(self, functional_tol: float, variational_tol: float) -> np.ndarray:
        return ((np.abs(self.functional_error) <= functional_tol)
                & (self.offdiagonal_error <= functional_tol)
                & (np.abs(self.variational_error) <= variational_tol))

    def table(self) -> str:
        lines = ["  n_pg   functional   variational   predicted mismatch   max off-diagonal"]
        for k in range(self.n_pg.size):
            lines.append(f"  {int(self.n_pg[k]):+4d}   {self.functional_error[k]:+.3e}   "
                         f"{self.variational_error[k]:+.3e}    {self.predicted_mismatch[k]:+.3e}"
                         f"           {self.offdiagonal_error[k]:.2e}")
        return "\n".join(lines)


def mode_gate(modes: ModeFunctions, derivs: ModeDerivatives, data: RadialData | None = None,
              sol: poisson.GravitySolution | None = None) -> GateReport:
    r"""Compare both second-order forms with :math:`\omega^2\delta` mode by mode."""
    data = refine(modes, derivs) if data is None else data
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r)) if sol is None else sol
    K = sum(functional_stiffness(data, sol).values())
    Kv = variational_stiffness(data, sol)
    w2 = modes.omega**2
    scale = np.sqrt(np.outer(w2, w2))
    off = np.abs(K / scale - np.diag(np.diag(K) / w2))
    return GateReport(n_pg=np.array(modes.n_pg), functional_error=np.diag(K) / w2 - 1,
                      variational_error=np.diag(Kv) / w2 - 1,
                      predicted_mismatch=np.diag(buoyancy_mismatch(modes, derivs)) / w2,
                      offdiagonal_error=off.max(axis=1), functional=K, variational=Kv)

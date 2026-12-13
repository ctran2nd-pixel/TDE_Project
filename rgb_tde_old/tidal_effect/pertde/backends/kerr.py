r"""Kerr backend: equatorial geodesics, the Marck frame, and the Kerr tidal tensor.

Black hole units throughout (:math:`G=c=M_{\rm BH}=1`), so :math:`R_p=6.2` and
:math:`a=0.99` mean what a reader of the relativistic literature expects.

Conventions, fixed once
-----------------------
* Equatorial orbits, :math:`\theta=\pi/2`, so the Carter constant of the stellar
  centre vanishes.
* Marginally bound, :math:`E=1`: the relativistic form of "parabolic".
* :math:`L_z>0` always; the **sign of the spin** carries the orbital sense.
  :math:`a>0` prograde, :math:`a<0` retrograde, :math:`a=0` Schwarzschild.

Both restrictions are *enforced*, not assumed. The published code exposes ``E``
and ``Q`` as parameters, hard-codes the marginally bound :math:`L_z` regardless,
and drops the :math:`E` from :math:`K=Q+(L_z-aE)^2`; setting :math:`E=0.99`
silently produces an orbit whose pericentre is not a turning point. Here that
raises.

Integration
-----------
The radial equation :math:`\Sigma\,\dd r/\dd\tau = \sqrt{\mathcal R(r)}` has a
square-root turning point at :math:`r=R_p`, where the right-hand side vanishes.
Starting an integrator there stalls, which is why the published code begins at
:math:`R_p(1+10^{-6})` and mirrors the outbound branch onto the inbound one.
That introduces an arbitrary constant, and the mirroring assumes :math:`\tau=0`
lies on the grid -- true only for odd ``N``, so with the shipped default of
``N=1000`` a sample is dropped and a double-width gap straddles pericentre.

We remove both problems by substituting

.. math:: r = R_p + u^2 ,

and integrating in :math:`u`. Since :math:`\mathcal R` has a simple root at
:math:`R_p`, write :math:`\mathcal R(r)=(r-R_p)\,S(r)` by exact synthetic
division; then :math:`\sqrt{\mathcal R}=u\sqrt{S}` and

.. math:: \frac{\dd\tau}{\dd u} = \frac{2u\,\Sigma}{\sqrt{\mathcal R}}
                                = \frac{2\,\Sigma}{\sqrt{S(r)}} ,

which is perfectly regular at :math:`u=0`. No offset, no stall, and no
cancellation: :math:`S` is evaluated directly rather than as a small difference
of large numbers. The inbound branch then follows from the exact symmetry of the
geodesic about pericentre, applied pointwise, so any grid works.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from ..types import OrbitSolution, TidalField


class GeodesicError(RuntimeError):
    """Raised when the geodesic cannot be constructed for the given parameters."""


# ----------------------------------------------------------------------
# algebra of the radial potential
# ----------------------------------------------------------------------
def horizon(spin: float) -> float:
    r"""Outer horizon :math:`r_+ = 1+\sqrt{1-a^2}`."""
    return 1.0 + np.sqrt(1.0 - spin**2)


def angular_momentum(Rp: float, spin: float) -> float:
    r"""Axial angular momentum of the marginally bound orbit with pericentre ``Rp``.

    .. math:: L_z = \frac{\sqrt{2R_p\,\Delta(R_p)} - 2a}{R_p - 2},
              \qquad \Delta(r)=r^2-2r+a^2 .

    Fixed by requiring that :math:`R_p` be a turning point of the radial
    potential at :math:`E=1`. In the Newtonian limit
    :math:`L_z\to\sqrt{2R_p}`, which the tests check.
    """
    delta = Rp**2 - 2.0 * Rp + spin**2
    if delta <= 0.0:
        raise GeodesicError(
            f"Rp={Rp} lies inside the horizon r+={horizon(spin):.4f} for a={spin}")
    return float((np.sqrt(2.0 * Rp * delta) - 2.0 * spin) / (Rp - 2.0))


def radial_potential_coefficients(spin: float, energy: float, Lz: float,
                                  carter: float = 0.0) -> np.ndarray:
    r"""Coefficients of :math:`\mathcal R(r)=c_4r^4+c_3r^3+c_2r^2+c_1r+c_0`.

    From :math:`\mathcal R = P^2 - \Delta\,(r^2 + (L_z-aE)^2 + \mathcal Q)` with
    :math:`P = E(r^2+a^2) - aL_z`. Note :math:`c_4=E^2-1` vanishes for a
    marginally bound orbit, so the quartic degenerates to a cubic -- which is
    correct, and is why the apocentre is at infinity.
    """
    a, E, Q = spin, energy, carter
    kappa = (Lz - a * E) ** 2
    B = E * a**2 - a * Lz
    return np.array([
        B**2 - a**2 * (kappa + Q),               # c0
        2.0 * (kappa + Q),                       # c1
        2.0 * E * B - kappa - Q - a**2,          # c2
        2.0,                                     # c3
        E**2 - 1.0,                              # c4
    ])


def _deflate_at(coeffs: np.ndarray, root: float) -> tuple[np.ndarray, float]:
    r"""Divide the polynomial by :math:`(r-\text{root})` exactly.

    Returns the reduced coefficients (ascending order) and the remainder, which
    is the residual :math:`\mathcal R(R_p)` and should be zero to round-off. This
    is what makes the substitution numerically clean: :math:`S` is evaluated
    directly instead of as :math:`\mathcal R/(r-R_p)`, which would be a ratio of
    two vanishing quantities near the turning point.
    """
    desc = coeffs[::-1]                      # highest power first
    out = np.empty(len(desc) - 1)
    acc = desc[0]
    for i in range(1, len(desc)):
        out[i - 1] = acc
        acc = desc[i] + root * acc
    return out[::-1], float(acc)             # ascending, remainder


def _polyval_asc(coeffs: np.ndarray, r):
    """Evaluate a polynomial given ascending-order coefficients."""
    out = np.zeros_like(np.asarray(r, dtype=float))
    for c in coeffs[::-1]:
        out = out * r + c
    return out


# ----------------------------------------------------------------------
# the orbit
# ----------------------------------------------------------------------
def orbit(Rp: float, N: int = 1001, *, spin: float = 0.0, energy: float = 1.0,
          carter: float = 0.0, mass_ratio: float = 0.0,
          tau: np.ndarray | None = None, span_factor: float = 0.012,
          rtol: float = 1e-11, atol: float = 1e-12) -> OrbitSolution:
    r"""Integrate an equatorial, marginally bound Kerr geodesic.

    Parameters
    ----------
    Rp
        Pericentre in :math:`GM_{\rm BH}/c^2`.
    N
        Number of samples on the default grid.
    spin
        Kerr spin :math:`a`; positive prograde, negative retrograde.
    energy, carter
        Must be ``1.0`` and ``0.0``. Present so the signature matches the
        Newtonian backend, and validated rather than ignored.
    tau
        Explicit proper-time grid, overriding ``N``.
    rtol, atol
        Integrator tolerances. The defaults are tight because the tidal energy
        is an integral of a rapidly varying quantity and a loose orbit shows up
        as a systematic shift in :math:`R_{\rm TDE}`.

    Raises
    ------
    GeodesicError
        If the parameters do not describe a valid non-plunging equatorial
        geodesic, or if the integration fails or falls short of the requested
        time span.
    """
    if energy != 1.0:
        raise GeodesicError(
            f"this backend implements marginally bound orbits (E=1); got E={energy}. "
            "The angular-momentum formula and the Marck angle both assume it, so "
            "accepting another value would silently produce an orbit whose "
            "pericentre is not a turning point.")
    if carter != 0.0:
        raise GeodesicError(
            f"equatorial orbits have Q=0; got Q={carter}. Inclined orbits need the "
            "polar equation, which this backend does not integrate.")
    if abs(spin) >= 1.0:
        raise GeodesicError(f"|a| must be < 1; got a={spin}")
    if Rp <= horizon(spin):
        raise GeodesicError(
            f"Rp={Rp} is inside the horizon r+={horizon(spin):.4f} for a={spin}")

    Lz = angular_momentum(Rp, spin)
    coeffs = radial_potential_coefficients(spin, energy, Lz, carter)
    S_coeffs, remainder = _deflate_at(coeffs, Rp)

    scale = max(abs(coeffs).max(), 1.0)
    if abs(remainder) > 1e-8 * scale:
        raise GeodesicError(
            f"Rp={Rp} is not a turning point of the radial potential "
            f"(residual {remainder:.3e}); the parameters are inconsistent")
    if _polyval_asc(S_coeffs, Rp) <= 0.0:
        raise GeodesicError(
            f"Rp={Rp} is not an outer turning point for a={spin}: the orbit "
            "plunges. This is below the marginally bound orbit.")

    if tau is None:
        from .newtonian import default_grid
        tau = default_grid(Rp, N, mass_ratio, span_factor)
    tau = np.asarray(tau, dtype=float)
    tau_max = float(np.abs(tau).max())

    # --- integrate the outbound branch in u, where r = Rp + u^2 --------
    def rhs(u, y):
        r = Rp + u * u
        Sigma = r * r
        S = _polyval_asc(S_coeffs, r)
        dtau_du = 2.0 * Sigma / np.sqrt(S)
        delta = r * r - 2.0 * r + spin**2
        P = energy * (r * r + spin**2) - spin * Lz
        dt_dtau = (-spin * (spin * energy - Lz) + (r * r + spin**2) * P / delta) / Sigma
        dphi_dtau = (-(spin * energy - Lz) + spin * P / delta) / Sigma
        K = (Lz - spin * energy) ** 2 + carter
        dpsi_dtau = np.sqrt(K) * (P / (K + r * r)
                                  + spin * (Lz - spin * energy) / K) / Sigma
        return [dtau_du, dt_dtau * dtau_du, dphi_dtau * dtau_du, dpsi_dtau * dtau_du]

    u_max = _estimate_u_max(Rp, tau_max)
    for _ in range(8):
        sol = solve_ivp(rhs, (0.0, u_max), [0.0, 0.0, 0.0, 0.0],
                        method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        if not sol.success:
            raise GeodesicError(
                f"geodesic integration failed for Rp={Rp}, a={spin}: {sol.message}")
        if sol.y[0, -1] >= tau_max:
            break
        u_max *= 1.6                          # reached less far than needed
    else:
        raise GeodesicError(
            f"could not reach tau={tau_max:.4g} for Rp={Rp}, a={spin}; "
            f"got {sol.y[0, -1]:.4g}")

    # --- invert tau(u) on the requested |tau| grid ---------------------
    u_dense = np.linspace(0.0, sol.t[-1], max(8 * len(tau), 4000))
    y_dense = sol.sol(u_dense)
    tau_dense = y_dense[0]
    if not np.all(np.diff(tau_dense) > 0):
        raise GeodesicError("tau(u) is not monotonic; integration is unreliable")

    u_of_tau = CubicSpline(tau_dense, u_dense, extrapolate=False)
    abs_tau = np.abs(tau)
    u_at = u_of_tau(abs_tau)
    if np.any(~np.isfinite(u_at)):
        raise GeodesicError("requested tau outside the integrated range")

    y_at = sol.sol(u_at)
    r_out = Rp + u_at**2
    t_out, phi_out, psi_out = y_at[1], y_at[2], y_at[3]

    # --- apply the exact symmetry about pericentre ---------------------
    # For an equatorial geodesic, r is even in tau while t, phi and psi are odd.
    # Applying this pointwise works for any grid, with or without a sample at
    # tau = 0, which is what removes the parity defect of the mirroring scheme.
    sign = np.sign(tau)
    sign[sign == 0] = 1.0
    t_out = sign * t_out
    phi_out = sign * phi_out
    psi_out = sign * psi_out

    # --- derivatives, evaluated analytically at the sampled radii -------
    Sigma = r_out**2
    delta = r_out**2 - 2.0 * r_out + spin**2
    P = energy * (r_out**2 + spin**2) - spin * Lz
    S_at = _polyval_asc(S_coeffs, r_out)
    Rdot = sign * np.sqrt(np.maximum(S_at, 0.0)) * u_at / Sigma
    tdot = (-spin * (spin * energy - Lz) + (r_out**2 + spin**2) * P / delta) / Sigma
    phidot = (-(spin * energy - Lz) + spin * P / delta) / Sigma
    K = (Lz - spin * energy) ** 2 + carter
    psidot = np.sqrt(K) * (P / (K + r_out**2)
                           + spin * (Lz - spin * energy) / K) / Sigma

    return OrbitSolution(
        tau=tau, R=r_out, Phi=phi_out, Rdot=Rdot, phidot=phidot,
        Psi=psi_out, psidot=psidot,
        Rp=float(Rp), spin=float(spin), energy=float(energy),
        carter=float(carter), kind="kerr",
        coord_t=t_out, tdot=tdot,
    )


def _estimate_u_max(Rp: float, tau_max: float) -> float:
    r"""Initial guess for the integration range.

    Uses the Newtonian parabola, :math:`\tau\simeq\tfrac{2}{3}\sqrt{2}\,r^{3/2}`
    in these units, inverted for :math:`r`. Only a starting point: the caller
    extends it until the integration actually spans ``tau_max``.
    """
    r_max = max((tau_max / 0.9428) ** (2.0 / 3.0), 2.0 * Rp)
    return float(np.sqrt(max(r_max - Rp, 1.0)) * 1.2)


# ----------------------------------------------------------------------
# the tidal field
# ----------------------------------------------------------------------
def tidal_field(orb: OrbitSolution) -> TidalField:
    r"""Kerr tidal tensor in the parallel-transported (Marck) frame.

    .. math::
       \mathcal E_{xx} &= \frac{1}{r^3}
         \Bigl(1 - 3\cos^2\psi\,\frac{r^2+\mathcal K}{r^2}\Bigr), \\
       \mathcal E_{yy} &= \frac{1}{r^3}
         \Bigl(1 - 3\sin^2\psi\,\frac{r^2+\mathcal K}{r^2}\Bigr), \\
       \mathcal E_{zz} &= \frac{1}{r^3}
         \Bigl(1 + \frac{3\mathcal K}{r^2}\Bigr), \\
       \mathcal E_{xy} &= -\frac{3\sin\psi\cos\psi\,(r^2+\mathcal K)}{r^5},

    with :math:`\mathcal K=(L_z-aE)^2` for an equatorial orbit.

    Compare the Newtonian tensor: the structure is identical with
    :math:`\Phi\to\psi`, and the single new ingredient is the factor
    :math:`1+\mathcal K/r^2 \ge 1` multiplying the anisotropic part.
    **Relativistic tides are stronger at the same separation**, which is the
    leading result of the relativistic model: the star absorbs energy faster and
    is disrupted earlier along its approach.

    Gauge note
    ----------
    The zero of :math:`\psi` is a choice of orientation for the
    parallel-transported frame. We set :math:`\psi(0)=0` at pericentre; the
    published code instead aligns :math:`\psi` with :math:`\Phi` at the start of
    the grid. The two differ by a constant rotation, which rotates the computed
    deformation by the same constant and therefore leaves every observable
    unchanged -- :math:`E_Q`, :math:`R_{\rm TDE}` and
    :math:`\dd M/\dd\varepsilon` are all invariant. Individual components of
    :math:`\mathcal E_{ij}` are **not**, so compare those between codes only up
    to that rotation. ``tests/test_gauge.py`` asserts the invariance.
    """
    if orb.kind != "kerr":
        raise ValueError(f"expected a kerr orbit, got {orb.kind!r}")

    Lz = angular_momentum(orb.Rp, orb.spin)
    K = (Lz - orb.spin * orb.energy) ** 2 + orb.carter

    N = orb.N
    E = np.zeros((3, 3, N))
    dEdt = np.zeros_like(E)

    r, rdot, psi, psidot = orb.R, orb.Rdot, orb.Psi, orb.psidot
    c, s = np.cos(psi), np.sin(psi)
    F = (r**2 + K) / r**2                    # the relativistic enhancement, >= 1

    E[0, 0] = (1.0 - 3.0 * c**2 * F) / r**3
    E[1, 1] = (1.0 - 3.0 * s**2 * F) / r**3
    E[2, 2] = (1.0 + 3.0 * K / r**2) / r**3
    E[0, 1] = E[1, 0] = -3.0 * s * c * F / r**3

    # Analytic derivatives. Writing G = (r^2 + K)/r^5 so that
    #   E_xx = 1/r^3 - 3 cos^2(psi) G,  E_xy = -3 sin(psi) cos(psi) G,
    # with  dG/dtau = (dG/dr) rdot  and  dG/dr = -(3 r^2 + 5 K)/r^6.
    G = (r**2 + K) / r**5
    dG = -(3.0 * r**2 + 5.0 * K) / r**6 * rdot
    d_inv_r3 = -3.0 * rdot / r**4

    dEdt[0, 0] = d_inv_r3 - 3.0 * (c**2 * dG - np.sin(2.0 * psi) * psidot * G)
    dEdt[1, 1] = d_inv_r3 - 3.0 * (s**2 * dG + np.sin(2.0 * psi) * psidot * G)
    dEdt[2, 2] = d_inv_r3 + 3.0 * K * (-5.0 * rdot / r**6)
    dEdt[0, 1] = dEdt[1, 0] = -1.5 * (np.sin(2.0 * psi) * dG
                                      + 2.0 * np.cos(2.0 * psi) * psidot * G)

    return TidalField(E=E, dEdt=dEdt, orbit=orb)


def relativistic_enhancement(Rp: float, spin: float = 0.0) -> float:
    r"""Return :math:`\mathcal E_{zz}^{\rm rel}/\mathcal E_{zz}^{\rm nwtn}` at pericentre.

    For :math:`a=0` and :math:`E=1` the angular momentum reduces to
    :math:`L_z^2 = 2R_p^2/(R_p-2)`, so :math:`\mathcal K/R_p^2 = 2/(R_p-2)` and

    .. math:: \frac{\mathcal E_{zz}^{\rm rel}}{\mathcal E_{zz}^{\rm nwtn}}
              \bigg|_{r=R_p} = 1 + \frac{6}{R_p-2} .

    An exact, parameter-free prediction that tests the geodesic solution, the
    angular-momentum formula and the tidal tensor together. It is a 50 per cent
    effect at :math:`R_p=14`, so relativistic tides are not a small correction
    where these events are interesting.
    """
    Lz = angular_momentum(Rp, spin)
    K = (Lz - spin) ** 2
    return float(1.0 + 3.0 * K / Rp**2)


# ----------------------------------------------------------------------
# stage two
# ----------------------------------------------------------------------
def four_velocity_at(orb: OrbitSolution, r: float, tau: float
                     ) -> tuple[float, float, float]:
    r"""Return :math:`(\dot t, \dot r, \dot\phi)` **analytically** at radius ``r``.

    Evaluated from the geodesic equations rather than interpolated from the
    sampled arrays. Linear interpolation onto the disruption point carries an
    :math:`\mathcal O(\dd\tau^2)` error which, at production grid spacing,
    breaks tetrad orthonormality at the :math:`10^{-5}` level -- easily enough to
    contaminate :math:`\delta E`. The closed forms cost nothing, so there is no
    reason to interpolate at all.

    ``tau`` is used only for the sign of :math:`\dot r`: inbound before
    pericentre, outbound after.
    """
    a, E = orb.spin, orb.energy
    Lz = angular_momentum(orb.Rp, a)
    sigma = r**2
    delta = r**2 - 2.0 * r + a**2
    P = E * (r**2 + a**2) - a * Lz

    S_coeffs, _ = _deflate_at(
        radial_potential_coefficients(a, E, Lz, orb.carter), orb.Rp)
    radial = (r - orb.Rp) * _polyval_asc(S_coeffs, r)

    sign = -1.0 if tau < 0.0 else 1.0
    rdot = sign * float(np.sqrt(max(float(radial), 0.0))) / sigma
    tdot = (-a * (a * E - Lz) + (r**2 + a**2) * P / delta) / sigma
    phidot = (-(a * E - Lz) + a * P / delta) / sigma
    return float(tdot), float(rdot), float(phidot)


def debris_constants(orb: OrbitSolution, disruption, units,
                     x_local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Perturbations :math:`(\delta E,\ \delta L_z,\ \delta\mathcal Q)` of displaced elements.

    Following Kesden (2012), a fluid element displaced by :math:`X^i` in the
    parallel-transported frame has

    .. math::
       \delta E &= -g_{\beta\gamma}\lambda_0^{\beta}X^i\lambda_i^{\alpha}
                   \Gamma^{\gamma}{}_{\alpha t}, \\
       \delta L_z &= +g_{\beta\gamma}\lambda_0^{\beta}X^i\lambda_i^{\alpha}
                     \Gamma^{\gamma}{}_{\alpha\phi}, \\
       \delta\mathcal K &= 2X^i\bigl[\lambda_0^{\alpha}\lambda_0^{\beta}
             \lambda_i^{\gamma}\nabla_{\gamma}(\Sigma\,l_{\alpha}n_{\beta})
             - r\,\lambda_i^{r}\bigr], \\
       \delta\mathcal Q &= \delta\mathcal K
             - 2(L_z-aE)(\delta L_z - a\,\delta E).

    In words: the energy of a geodesic is the projection of its four-momentum on
    the timelike Killing vector, so displacing an element changes it through the
    variation of that Killing vector across the displacement -- which is what the
    Christoffel symbols encode. :math:`\delta L_z` is the same statement for the
    axial Killing vector and :math:`\delta\mathcal K` for the Killing tensor.

    Frames
    ------
    Stage one computes the deformation in the parallel-transported frame, while
    these expressions are written in the explicit auxiliary tetrad. The two
    differ by the rotation through the Marck angle :math:`\psi`, applied here to
    the *displacement*:

    .. math:: X_{\rm aux}^j = \mathsf R^j{}_i(\psi)\,X_{\rm PT}^i .

    This is a change of basis, not an extra physical rotation. Doing it twice --
    rotating both the tetrad and the components -- is a mistake that produces
    plausible, wrong answers, so it is done in exactly one place: here.

    Parameters
    ----------
    x_local : ndarray, shape (3, n)
        Displacements in the parallel-transported frame, in :math:`R_\star`.
    """
    from . import kerr_geometry as kg

    tau = disruption.tau
    r = disruption.R
    psi = disruption.Psi

    a, E = orb.spin, orb.energy
    Lz = angular_momentum(orb.Rp, a)
    tdot, rdot, phidot = four_velocity_at(orb, r, tau)

    g = kg.metric(r, a)
    C = kg.christoffel(r, a)
    L = kg.tetrad(r, a, Lz, tdot, rdot, phidot, carter=orb.carter, energy=E)
    l_up, n_up = kg.principal_null_vectors(r, a)
    dT = kg.d_sigma_ln(r, a)

    orthonormality = kg.check_tetrad(L, g)
    if not np.isfinite(orthonormality) or orthonormality > 1e-6:
        raise GeodesicError(
            f"tetrad is not orthonormal at r={r:.6f} (max deviation "
            f"{orthonormality:.2e}); the debris constants would be meaningless")

    # PT frame -> auxiliary tetrad basis: rotate the components by psi.
    c, s = np.cos(psi), np.sin(psi)
    x = np.asarray(x_local, dtype=float) * units.R_star_bh
    X = np.stack([c * x[0] + s * x[1], -s * x[0] + c * x[1], x[2]])

    lam_i = L[:, 1:]          # lambda^mu_i, spatial legs
    lam_0 = L[:, 0]           # four-velocity
    sigma = r**2 + a**2 * np.cos(np.pi / 2) ** 2

    # --- delta E and delta Lz -----------------------------------------
    inter_t = np.einsum("ai,ga->gi", lam_i, C[:, :, 0])      # Gamma^g_{a t} lambda^a_i
    inter_p = np.einsum("ai,ga->gi", lam_i, C[:, :, 3])      # Gamma^g_{a phi} lambda^a_i
    dE = -np.einsum("bg,b,gi,in->n", g, lam_0, inter_t, X)
    dLz = np.einsum("bg,b,gi,in->n", g, lam_0, inter_p, X)

    # --- delta K ------------------------------------------------------
    T = np.einsum("a,b->ab", l_up, n_up) * sigma
    term2 = np.einsum("agm,mb->gab", C, T)
    term3 = np.einsum("bgm,am->gab", C, T)
    nabla_T = dT + term2 + term3
    nabla_T_low = np.einsum("am,bn,gmn->gab", g, g, nabla_T)

    bracket = np.einsum("a,b,gi,gab->i", lam_0, lam_0, lam_i, nabla_T_low)
    bracket = bracket - r * lam_i[1]
    dK = 2.0 * np.einsum("i,in->n", bracket, X)

    dQ = dK - 2.0 * (Lz - a * E) * (dLz - a * dE)
    return dE, dLz, dQ


def fallback_time(dE: np.ndarray, dLz: np.ndarray, dQ: np.ndarray, *,
                  spin: float, Lz: float, energy: float = 1.0,
                  n_quad: int = 96, chunk: int = 50_000
                  ) -> tuple[np.ndarray, np.ndarray]:
    r"""Kerr radial period of each perturbed geodesic.

    Returns
    -------
    T : ndarray
        Coordinate-time radial period in :math:`GM_{\rm BH}/c^3`, ``nan`` unless
        the element is bound with a turning point outside the horizon.
    fate : ndarray
        Bound, unbound or **captured** -- the third channel has no Newtonian
        counterpart and is why a relativistic run returns a bound fraction below
        one half.
    """
    from ..debris import Fate
    from .kerr_period import radial_periods

    res = radial_periods(spin, energy + np.asarray(dE), Lz + np.asarray(dLz),
                         np.asarray(dQ), n_quad=n_quad, chunk=chunk)
    fate = np.full(res.T_r.shape, int(Fate.UNBOUND), dtype=np.int8)
    fate[res.bound] = int(Fate.CAPTURED)
    fate[res.valid] = int(Fate.BOUND)
    return res.T_r, fate

# Audit 47: one deformable star and one point mass

Status: PASS. No core edits required.

The targeted check used `Star.load(modes="f")` for a 0.15 solar-mass star and `Star.load(modes="none")` for an equal-mass companion. It integrated an incoming hyperbolic encounter from 20 stellar radii to the same outgoing separation, with nominal pericenter 4 stellar radii and asymptotic speed `0.08 sqrt(M/Rstar)`. The nominal trajectory is safely outside contact. The calculation tests one weak encounter and does not claim capture. The zero-mode object retains its supplied stellar radius as a contact exclusion radius, so this is a gravitational point-mass response limit rather than a radius-zero object.

The script `47_one_deformable_limit.py` reproduces this report and writes `47_one_deformable_limit.json`. It additionally runs two deformable equal stars and reverses the ownership of the single active mode. All three integrations terminate at the outgoing radius.

| Quantity | One deformable star | Two deformable stars |
|---|---:|---:|
| State dimension | 16 | 26 |
| Initial orbital energy | 1.9446191154579972e-4 | 1.9446191154579972e-4 |
| Final orbital energy | 1.9417836907373916e-4 | 1.9389407349147247e-4 |
| Final total mode energy | 2.7370242132087473e-7 | 5.481602352973913e-7 |
| Final interaction energy | 9.840050706764923e-9 | 1.967781861596862e-8 |
| Maximum absolute total-energy drift | 9.19e-16 | 1.09e-15 |
| Energy drift divided by exchange scale | 1.24e-10 | 7.33e-11 |
| Relative total-angular-momentum drift | 1.36e-14 | 1.56e-14 |

Energies above use the solver's `G = Msun = Rsun = 1` units. The one-star final orbital-energy loss equals the final mode plus interaction energy to the numerical error. The two-star total mode energy is 2.0027599049 times the one-star result. The departure from exactly two is expected because the doubled backreaction slightly changes the actual orbital drive. At an identical instantaneous state containing two identical quadrupoles, the tidal acceleration is exactly twice the one-quadrupole acceleration to 8.5e-15 relative error.

For the nondeformable companion, every sampled quadrupole, mode energy, mass-weighted RMS displacement, sampled surface displacement, and conservative surface bound is exactly zero. The first star's sampled maximum surface displacement is 0.0216311 Rstar and its rigorous maximum bound is 0.0311710 Rstar. Swapping which equal-mass star owns the active mode yields exactly identical relative orbit and canonical active-mode state, with the diagnostic star columns exchanged. This checks both the empty-first-block and empty-second-block array paths.

The inertial positions and velocities reconstructed as `z1 = M2 R/(M1+M2)` and `z2 = -M1 R/(M1+M2)` have exactly zero numerical center-of-mass and total linear-momentum residual in these equal-mass cases. For an independent unequal-mass force check, the active star has mass 0.15 solar masses and the mode-free companion has mass 0.3 solar masses. Constructing the quadrupole directly from its STF components gives

\[
\mu\,\boldsymbol a_{\rm tide}
=\frac{3M_2}{r^4}\left[Q_1\boldsymbol n
-\frac52(\boldsymbol n^TQ_1\boldsymbol n)\boldsymbol n\right].
\]

This independently formed force agrees with the implemented acceleration after multiplication by the reduced mass to 3.10e-14 relative error. The individual forces obtained from the relative acceleration are opposite, as required by a translationally invariant interaction potential. The companion mass and reduced mass are both present in the correct places.

The original `legacy/TDECalculator.py` computes the same radial overlap definitions, `overlap_Q = D**2/N` and `overlap_xi = D/N`. Its retarded quadrupole kernel is proportional to

\[
G_Q(\Delta t)=\frac{16\pi}{15}MR_\star^2
\sum_n\frac{D_n^2}{N_n}\frac{\sin(\omega_n\Delta t)}{\omega_n},
\qquad
Q_{ij}(t)=-\int_{t_0}^{t}G_Q(t-t')E_{ij}(t')\,dt'.
\]

The legacy code expresses the mass as its black-hole mass ratio and the length in its black-hole units. After converting to common physical units, this is the displayed formula. The new canonical variables satisfy

\[
\ddot u_n+\omega_n^2u_n=-\frac{c_n}{2}E,
\qquad Q_n=c_nu_n,
\qquad
\frac{c_n^2}{2}=\frac{16\pi}{15}MR_\star^2\frac{D_n^2}{N_n}.
\]

With zero initial mode amplitude and velocity, integrating this equation on a prescribed orbit gives precisely the legacy retarded response. A separate numerical comparison used a smooth prescribed STF field component `0.003 cos(0.7 omega t) + 0.002 sin(1.3 omega t)` over `5/omega`. The independently evaluated retarded integral and the canonical oscillator ODE agree to 1.73e-12 relative error, with the kernel coefficient equal at floating-point precision.

This agreement concerns the stellar linear response for an identical supplied tidal history. It does not assert equivalence between the legacy relativistic black-hole trajectory and the new Newtonian stellar-binary orbit. Backreaction is a new dynamical equation in the latter model.

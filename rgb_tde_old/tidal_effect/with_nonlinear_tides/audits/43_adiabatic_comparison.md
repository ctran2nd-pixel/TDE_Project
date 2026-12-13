# Audit 43: static equilibrium tide versus dynamical capture

Status: passed. A separate six-dimensional static-tide integration reproduces the conservative return of orbital energy at equal incoming and outgoing separation. The final coupled result has a physically distinct channel for storing orbital energy in freely ringing modes.

## Derivation and factor of two

For each canonical mode, the potential energy is

\[
V_n=\frac12\omega_n^2 u_n:u_n+\frac12c_nu_n:E_A.
\]

Instantaneous minimization at fixed separation gives

\[
u_n^{\rm eq}=-\frac{c_n}{2\omega_n^2}E_A,
\qquad Q_A^{\rm eq}=-\lambda_A E_A,
\qquad \lambda_A=\sum_n\frac{c_n^2}{2\omega_n^2}.
\]

At that minimum, the sum of internal elastic and interaction energy is

\[
V_A^{\rm eq}=-\frac{\lambda_A}{4}E_A:E_A
=-\frac{3G^2M_B^2\lambda_A}{2R^6}.
\]

Thus the strictly instantaneous static approximation, which omits internal kinetic energy and all retardation, has

\[
U_{\rm static}(R)=-\frac{C}{R^6},\qquad
C=\frac32G^2(M_2^2\lambda_1+M_1^2\lambda_2),
\]

\[
\ddot{\boldsymbol R}
=-\frac{G(M_1+M_2)}{R^2}\boldsymbol n
-\frac{6C}{\mu R^7}\boldsymbol n.
\]

Substituting equilibrium quadrupoles into the interaction energy alone gives twice this negative potential. The positive elastic energy supplies the other half and must be retained. Equivalently, the full orbital force evaluated at equilibrium modes agrees with the derivative of the minimized total potential.

This force is central. Orbital angular momentum is conserved, and

\[
H_{\rm static}=E_{\rm orb}-C/R^6
\]

is constant. At the same incoming and outgoing radius, \(E_{\rm orb,out}=E_{\rm orb,in}\). Consequently a positive-energy incoming orbit which returns to large separation cannot be tidally captured by this instantaneous conservative potential. Deflection, pericenter, and apsidal precession can still change. Collision or nonreturn into the singular short-range potential would be a different outcome and would invalidate interpreting that mathematical branch as a detached stellar capture.

The implemented dynamical theory instead retains finite-frequency internal coordinates and their kinetic energy. Free stellar oscillations can carry positive energy away from the first encounter, leaving negative orbital energy even without damping. A subsequent undamped passage can transfer energy back to the orbit. The available run therefore establishes a first-pass bound outgoing orbit, not permanent capture.

## Independent numerical check

The companion script loads exactly the initial relative position and velocity from `results/capture.npz`, along with the same two complete `MAMS0p15Msun` mode lists. It then evolves only the six orbital variables in the independently coded static central potential with DOP853, relative tolerance \(10^{-12}\), absolute tolerance \(10^{-15}\), and maximum step \(0.2t_{\rm dyn,*}\). Integration stops at the outgoing crossing of \(60R_*\). Pericenter comes from a radial-velocity event.

Each star has \(\lambda_A=2.1204073619209625\times10^{-5}\) in the solver's \(G=M_\odot=R_\odot=1\) units, giving \(C=1.431274969296649\times10^{-6}\).

| Quantity | Instantaneous static tide | Coupled dynamical tides |
|---|---:|---:|
| Incoming \(E_{\rm orb}/(GM_*^2/R_*)\) | \(+1.0000000000\times10^{-4}\) | \(+1.0000000000\times10^{-4}\) |
| Outgoing \(E_{\rm orb}/(GM_*^2/R_*)\) | \(+9.99999999995\times10^{-5}\) | \(-5.32868844520\times10^{-4}\) |
| Actual minimum separation \(R_{\min}/R_*\) | 2.99637292109 | 2.99600217386 |
| Elapsed time to outgoing \(60R_*\), s | 108623.037515 | 109296.403550 |
| First-pass outgoing bound orbit | No | Yes |

The static calculation changes orbital energy by only \(-6.16\times10^{-17}\) in global energy units between equal-radius endpoints. Its maximum total-energy error is \(2.93\times10^{-15}\), and its relative angular-momentum error is \(3.59\times10^{-14}\).

The initial static potential is \(-7.62\times10^{-13}\). Hence using the same initial position and velocity with equilibrium deformation makes the initial static total energy slightly smaller than the zero-mode dynamical initial energy. It remains positive, and this finite-radius difference is approximately \(6.27\times10^{-8}\) of the positive incoming orbital energy. It does not account for the dynamical capture result.

The method comparison is specifically instantaneous equilibrium versus evolved oscillations. The main solver's `mode_initialization="adiabatic"` option only sets the initial mode amplitudes and velocities. The subsequent evolution still follows the full dynamical equations and must not be confused with replacing the entire time evolution by this static potential.

Reproduce with `python ../audits/43_adiabatic_comparison.py` from the package directory. Full numerical values are recorded in `43_adiabatic_comparison.json`. No shared solver code was changed.

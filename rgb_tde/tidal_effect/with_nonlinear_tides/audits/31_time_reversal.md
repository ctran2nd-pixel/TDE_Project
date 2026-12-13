# Audit 31: Conservative time reversal

The implemented vector field passes the time-reversal parity check exactly in floating-point arithmetic for the tested state. A full forward and reversed integration recovers the orbit to approximately double-precision roundoff and the free multimode state to a relative energy-norm error of \(8.58\times10^{-12}\) with the tighter tolerance. No solver change is indicated by this check.

For the state \(y=(\boldsymbol R,\boldsymbol V,u,p)\), define

\[
\mathcal T y=(\boldsymbol R,-\boldsymbol V,u,-p).
\]

The autonomous conservative equations must obey

\[
f(\mathcal T y)=-\mathcal T f(y),\qquad
H(\mathcal T y)=H(y),\qquad
\boldsymbol J(\mathcal T y)=-\boldsymbol J(y).
\]

The potential, including the orbit-mode interaction, depends on \(\boldsymbol R,u\). Its forces therefore remain unchanged. The kinetic terms are quadratic in the orbital velocity and canonical mode momenta. Both orbital angular momentum and mode angular momentum change sign. This statement uses the undamped, nonrotating model implemented here.

The test uses all 11 modes of the \(0.15\,M_\odot\) star and all 31 modes of the \(0.30\,M_\odot\) star. All five real STF components are active, giving 426 dynamical state variables. The separation and velocity have nonzero Cartesian components, and independently seeded free oscillations break the usual coordinate-plane reflection symmetry. The initial separation is five times the sum of the stellar radii. Free excitation is added to the adiabatic initial tide with an energy of \(3.65364\times10^{-8}\) in code units. The fixed random seed is 313131.

Each integration leg lasts 3.75854 code time units, or 5,986.82 seconds. This is one tenth of the circular Kepler period at the starting separation and about 49.5 periods of the fastest retained mode. The procedure integrates forward, negates every orbital velocity and every mode momentum, and integrates forward again for the same duration. The final target is \(\mathcal T y_0\). The complete sampled retraced trajectory is compared as well.

For mode errors the denominator is the physical oscillator-energy norm

\[
S=\left[\sum_{n,a}\left(\omega_n^2 u_{0,na}^2+p_{0,na}^2\right)\right]^{1/2}.
\]

The displacement and momentum residuals below are \(\|\omega\delta u\|/S\) and \(\|\delta p\|/S\), respectively. This avoids dividing individual nearly zero coordinates and weights every mode consistently with its energy.

| Check | \(\mathrm{rtol}=10^{-9}\), \(\mathrm{atol}=10^{-14}\) | \(\mathrm{rtol}=10^{-12}\), \(\mathrm{atol}=10^{-17}\) |
|---|---:|---:|
| Endpoint position error / initial separation | \(1.12\times10^{-15}\) | \(2.13\times10^{-15}\) |
| Endpoint velocity error / initial speed | \(1.82\times10^{-15}\) | \(5.12\times10^{-15}\) |
| Endpoint mode displacement error / \(S\) | \(1.10\times10^{-8}\) | \(4.53\times10^{-12}\) |
| Endpoint mode momentum error / \(S\) | \(1.77\times10^{-8}\) | \(7.29\times10^{-12}\) |
| Combined endpoint mode error / \(S\) | \(2.08\times10^{-8}\) | \(8.58\times10^{-12}\) |
| Maximum complete retraced mode error / \(S\) | \(2.53\times10^{-8}\) | \(1.01\times10^{-11}\) |
| Accepted steps per integration leg | 524 | 1,241 |

The algebraic vector-field residual, Hamiltonian parity difference, and angular-momentum parity residual are all exactly zero for this input. The minimum separation is 4.48676 times the sum of the stellar radii. The maximum rigorous surface-displacement bounds are 1.36% and 0.965% of the respective stellar radii. Both integration legs reach the requested time limit.

DOP853 is an adaptive Runge–Kutta solver and is not an exactly symmetric discrete integrator. The finite reversal residual is therefore expected. The convergence of the oscillator residual with tighter tolerances supports the implemented conservative dynamics. This short test does not establish long-term symplectic stability, long-term phase accuracy, or persistence of tidal capture.

Reproduce with `python audits/31_time_reversal.py --repo /absolute/path/to/PerTDE-binary`. The accompanying JSON contains the full numeric output. The script only reads the solver and model data and writes its audit output.

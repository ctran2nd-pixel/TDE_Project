# Audit 44: Newtonian homology symmetry

**Verdict: PASS.** The coupled orbit, all five STF components per mode, energy, angular momentum, and displacement diagnostics obey the expected Newtonian homology. No solver changes were made.

Let the masses scale by a positive factor \(a\), and both stellar radii and orbital distances by a positive factor \(b\). Define \(\tau=\sqrt{b^3/a}\). At corresponding times \(t'=\tau t\), a homologous model has

\[
M_A'=aM_A,\qquad R_A'=bR_A,\qquad
\rho_A'(x)=(a/b^3)\rho_A(x),\qquad
\omega_{An}'=\omega_{An}/\tau.
\]

The fractional radius \(x\), dimensionless radial and horizontal eigenfunctions, and mode labels remain fixed. In the definitions of \(N\) and \(D\), the factor \(R_A^3/M_A\) cancels the density scaling, so \(N'=N\) and \(D'=D\). The dimensionless binding coefficient \(U\) is fixed.

With canonical normalization \(u=\operatorname{sgn}(D)\sqrt{(8\pi/15)M_AR_A^2N}\,q\), the physical dimensionless modal amplitudes \(q\) stay fixed. Therefore

\[
\begin{aligned}
\mathbf R'&=b\mathbf R,&
\mathbf V'&=\sqrt{a/b}\,\mathbf V,\\
u'&=\sqrt a\,b\,u,&
p'&=a/\sqrt b\,p,\\
c'&=\sqrt a\,b\,c,&
Q'&=ab^2Q,\\
\mathcal E'&=(a/b^3)\mathcal E.&
\end{aligned}
\]

The force per unit reduced mass scales as \(a/b^2\). The modal acceleration scales as \(a^{3/2}/b^2\). These are exactly the factors obtained by differentiating the transformed velocities and modal momenta with respect to \(t'\). Both the monopole and quadrupole force terms obey the same transformation.

Every term of the Hamiltonian scales by \(a^2/b\), including the interaction energy. Orbital and modal angular momenta both scale by \(a^{3/2}b^{1/2}\). Further consequences are

\[
H'=\frac{a^2}{b}H,\quad
\mathbf J'=a^{3/2}b^{1/2}\mathbf J,\quad
\lambda'=b^5\lambda,\quad
k_2'=k_2.
\]

The RMS and surface displacement fractions, eccentricity, and mode-energy-to-binding-energy fractions are invariant. The surface enclosure gap scales by \(b\).

The reproducible check constructs synthetic homologous copies of the supplied 0.15 and 0.3 solar-mass models, retaining all 11 and 31 modes. It uses \(a=3.7\), \(b=1.6\), a nonplanar orbit, and small random free excitations in every STF component. The 426-dimensional state is evolved through 0.3 reference circular periods with the maximum time step transformed by \(\tau\). The two runs each accepted 3,736 steps.

| Quantity | Maximum relative discrepancy |
| --- | ---: |
| Algebraic RHS mapping, any block | \(1.67\times10^{-16}\) |
| Position trajectory | \(1.05\times10^{-14}\) |
| Velocity trajectory | \(8.98\times10^{-15}\) |
| Canonical displacement trajectory | \(4.24\times10^{-14}\) |
| Canonical momentum trajectory | \(1.14\times10^{-13}\) |
| Total energy scaling | \(1.64\times10^{-14}\) |
| Total angular momentum scaling | \(9.78\times10^{-15}\) |
| All displacement-fraction diagnostics | \(5.65\times10^{-14}\) |
| Stellar coupling, deformability, Love number, and binding energy | \(5.55\times10^{-16}\) |

These comparisons divide the maximum absolute discrepancy by the maximum absolute expected quantity in each block, avoiding misleading pointwise relative errors at zero crossings. Both runs conserve total energy to better than \(9\times10^{-15}\) of the reference energy scale.

This homology is a mathematical symmetry of the model with fixed dimensionless density profiles and eigenfunctions. It does **not** predict the physical mass-radius relation, mode spectrum, or evolutionary state of real stars. The empirical legacy \(\gamma\) value is copied unchanged as passive metadata and is not used in the orbit-mode dynamics.

Reproduce from the package directory with `python ../audits/check_44_scaling_symmetry.py`. Exact numerical results are in `44_scaling_symmetry.json`.

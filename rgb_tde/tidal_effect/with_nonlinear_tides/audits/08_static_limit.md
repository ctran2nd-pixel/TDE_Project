# Audit 08 — Equilibrium tide and circular-orbit limit

The proposed action has the correct equilibrium-tide normalization and attractive radial force. This check uses its stated STF contraction over all Cartesian indices, including both entries of every off-diagonal component.

For star \(A\), companion \(B\), and mode \(n\), the proposed action is
\[
L_{An}=\frac{4\pi}{15}M_AR_A^2N_{An}
\left(\dot q_{An,ij}\dot q_{An,ij}-\omega_{An}^2q_{An,ij}q_{An,ij}\right)
-\frac12 Q_{An,ij}E_{A,ij},
\qquad
Q_{An,ij}=\frac{16\pi}{15}M_AR_A^2D_{An}q_{An,ij}.
\]
Its variation gives
\[
\ddot q_{An,ij}+\omega_{An}^2q_{An,ij}
=-\frac{D_{An}}{N_{An}}E_{A,ij}.
\]
For a slowly varying field, at leading order in its characteristic frequency divided by each relevant \(\omega_{An}\),
\[
q_{An,ij}^{\rm ad}=-\frac{D_{An}}{N_{An}\omega_{An}^2}E_{A,ij},
\qquad
Q_{A,ij}^{\rm ad}=-\lambda_A E_{A,ij},
\qquad
\boxed{\lambda_A=\frac{16\pi}{15}M_AR_A^2
\sum_n\frac{D_{An}^2}{N_{An}\omega_{An}^2}.}
\]
Here \([\lambda_A]=M L^2T^2=L^5/G\). Positive mode norms and real nonzero mode frequencies give \(\lambda_A\geq0\).

The mode restoring energy and the interaction energy must both be retained when eliminating the modes,
\[
U_{{\rm mode},A}^{\rm ad}
=\frac{4\pi}{15}M_AR_A^2
\sum_n\frac{D_{An}^2}{N_{An}\omega_{An}^2}E_{A,ij}E_{A,ij}
=\frac14\lambda_A E_{A,ij}E_{A,ij},
\]
\[
U_{{\rm int},A}^{\rm ad}=-\frac12\lambda_A E_{A,ij}E_{A,ij},
\qquad
\boxed{U_{{\rm tidal},A}^{\rm ad}=-\frac14\lambda_A E_{A,ij}E_{A,ij}.}
\]
For the monopole field used in the proposal,
\[
E_{A,ij}=\frac{GM_B}{R^3}(\delta_{ij}-3n_in_j),
\qquad
E_{A,ij}E_{A,ij}=\frac{6G^2M_B^2}{R^6}.
\]
The effective conservative potential therefore is
\[
\boxed{U_{\rm eff}(R)=-\frac{GM_1M_2}{R}
-\frac{3G^2}{2R^6}(M_2^2\lambda_1+M_1^2\lambda_2).}
\]
Its radial force is
\[
\boxed{F_R=-\frac{GM_1M_2}{R^2}
-\frac{9G^2}{R^7}(M_2^2\lambda_1+M_1^2\lambda_2).}
\]
Direct substitution into the proposed dynamical force gives exactly the same result. In detail,
\[
Q_{A,nn}=\frac{2\lambda_AGM_B}{R^3},\qquad
Q_{A,ij}n_j=Q_{A,nn}n_i,
\]
\[
\frac{3GM_B}{R^4}
\left(Q_{A,ij}n_j-\frac52Q_{A,nn}n_i\right)
=-\frac{9G^2M_B^2\lambda_A}{R^7}n_i.
\]
For a circular orbit at radius \(R\), with \(\mu=M_1M_2/(M_1+M_2)\), the leading adiabatic frequency follows from \(\mu R\Omega^2=-F_R\),
\[
\boxed{\Omega^2=\frac{G(M_1+M_2)}{R^3}
+\frac{9G^2}{\mu R^8}(M_2^2\lambda_1+M_1^2\lambda_2).}
\]

## The factor-of-two trap

Substituting \(Q_A=-\lambda_AE_A\) into \(U_{{\rm int},A}\) alone and then taking its total derivative gives twice the physical tidal force. The restoring energy contributes the other \(+\lambda_AE_A^2/4\). Equivalently, the full dynamical force is obtained by varying the interaction with respect to \(\boldsymbol R\) at fixed \(q_{An,ij}\), and only then inserting the equilibrium response. Both procedures give \(-\lambda_AE_A^2/4\) as the effective potential. The equality follows from stationarity of the total potential with respect to every eliminated mode.

## Numerical checks implied by this result

1. At any prescribed separation, set each \(q_{An}\) to its static value and compare the implemented tidal force with the analytic \(R^{-7}\) expression. This is an exact algebraic test of the stated model and involves no orbital time integration.
2. Compare the implemented force with a centered finite difference of \(U_{\rm eff}(R)\). Include the restoring energy when building the eliminated potential.
3. In an orbit integration, the circular-frequency formula is an asymptotic test requiring \(2\Omega\ll\omega_{An}\) for every appreciably contributing mode. The rotating field contains a constant \(m=0\) piece and \(m=\pm2\) pieces at frequency \(2\Omega\). Their exact driven response uses denominators \(\omega_{An}^2\) and \(\omega_{An}^2-4\Omega^2\), respectively.
4. Preparing an adiabatic circular orbit requires both \(q_{An}=-D_{An}E_A/(N_{An}\omega_{An}^2)\) and \(\dot q_{An}=-D_{An}\dot E_A/(N_{An}\omega_{An}^2)\) at leading order. Setting \(\dot q=0\) at a finite rotating tide excites free oscillations and weakens this comparison. A periodic forced-mode initialization can avoid them.

For a simple dimensionless unit test, take \(G=M_1=M_2=\lambda_1=\lambda_2=1\) and \(R=10\). Then \(\mu=1/2\), \(U_{\rm eff}=-0.100003\), \(F_R=-0.0100018\), and \(\Omega^2=0.00200036\).

This is an independent algebraic audit. No orbital integration or convergence measurement was performed for this report.

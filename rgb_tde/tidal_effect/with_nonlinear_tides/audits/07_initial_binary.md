# Audit 07 — circular binary initial data

The conservative orbit–mode equations admit an exactly circular solution with a constant axisymmetric response and a quadrupole that rotates at twice the orbital frequency. Its initial mode velocities are essential. The orbital frequency must include the quadrupole force evaluated on this same response.

This audit derives that solution for spherical, nonrotating stellar backgrounds, linear quadrupolar oscillators, and the monopole–quadrupole interaction. It does not modify the solver or assume damping.

## Mode convention and tidal projections

For star \(A\), let \(B\ne A\) be its companion. Use a separation \(R\), phase \(\phi=\Omega t+\phi_0\), and

\[
\boldsymbol n=(\cos\phi,\sin\phi,0),\qquad
E_{A,ij}=\frac{GM_B}{R^3}(\delta_{ij}-3n_in_j).
\]

The three orthonormal STF tensors in the orbital plane are

\[
B_0=\frac{\operatorname{diag}(-1,-1,2)}{\sqrt6},\qquad
B_c=\frac{\operatorname{diag}(1,-1,0)}{\sqrt2},\qquad
B_s=\frac{\boldsymbol e_x\boldsymbol e_y+\boldsymbol e_y\boldsymbol e_x}{\sqrt2}.
\]

They obey \(B_a:B_b=\delta_{ab}\). Direct contraction gives

\[
E_{A,0}=\sqrt{\frac32}\frac{GM_B}{R^3},\qquad
E_{A,c}=-\frac3{\sqrt2}\frac{GM_B}{R^3}\cos2\phi,\qquad
E_{A,s}=-\frac3{\sqrt2}\frac{GM_B}{R^3}\sin2\phi.
\tag{1}
\]

The two remaining STF components have zero forcing. Their amplitudes and velocities can consistently vanish. For each radial mode \(n\), the canonical equations and quadrupole are

\[
\ddot u_{An,a}+\omega_{An}^2u_{An,a}
=-\frac{c_{An}}2E_{A,a},\qquad
Q_{A,ij}=\sum_{n,a}c_{An}u_{An,a}B_{a,ij}.
\tag{2}
\]

The canonical mode energy is \(\tfrac12\sum_{An,a}(\dot u_{An,a}^2+\omega_{An}^2u_{An,a}^2)\). In the original PerTDE normalization,

\[
u_{An,a}=\sqrt{\frac{8\pi}{15}M_AR_A^2N_{An}}\,q_{An,a},\qquad
c_{An}=\sqrt{\frac{32\pi}{15}M_AR_A^2}\frac{D_{An}}{\sqrt{N_{An}}}.
\tag{3}
\]

The sign of \(c_{An}\) follows the eigenfunction convention and cancels from the induced quadrupole response.

## Forced circular solution

Assume \(\omega_{An}>0\) and \(\omega_{An}^2\ne4\Omega^2\). Substitution of the constant and twice-orbital-frequency components of (1) into (2) yields

\[
u_{An,0}=-\frac{c_{An}}{2\omega_{An}^2}
\sqrt{\frac32}\frac{GM_B}{R^3},
\]
\[
\begin{pmatrix}u_{An,c}\\u_{An,s}\end{pmatrix}
=\frac{3c_{An}GM_B}{2\sqrt2 R^3(\omega_{An}^2-4\Omega^2)}
\begin{pmatrix}\cos2\phi\\\sin2\phi\end{pmatrix},
\tag{4}
\]
\[
\dot u_{An,0}=0,\qquad
\begin{pmatrix}\dot u_{An,c}\\\dot u_{An,s}\end{pmatrix}
=\frac{3c_{An}GM_B\Omega}{\sqrt2 R^3(\omega_{An}^2-4\Omega^2)}
\begin{pmatrix}-\sin2\phi\\\cos2\phi\end{pmatrix}.
\tag{5}
\]

At \(\phi_0=0\), the complete mode data are therefore

\[
\boxed{
\begin{aligned}
u_{An,0}(0)&=-\frac{c_{An}GM_B}{2R^3\omega_{An}^2}\sqrt{\frac32},&
\dot u_{An,0}(0)&=0,\\
u_{An,c}(0)&=\frac{3c_{An}GM_B}{2\sqrt2R^3(\omega_{An}^2-4\Omega^2)},&
\dot u_{An,c}(0)&=0,\\
u_{An,s}(0)&=0,&
\dot u_{An,s}(0)&=2\Omega u_{An,c}(0).
\end{aligned}}
\tag{6}
\]

The relative orbital initial data are

\[
\boldsymbol R(0)=(R,0,0),\qquad
\dot{\boldsymbol R}(0)=(0,R\Omega,0).
\tag{7}
\]

For a center-of-mass frame, the stellar positions are \(\boldsymbol z_1=M_2\boldsymbol R/(M_1+M_2)\) and \(\boldsymbol z_2=-M_1\boldsymbol R/(M_1+M_2)\), with the same mass factors multiplying the relative velocity.

The response (4) contains no added homogeneous oscillation. The rotating components still carry angular momentum. With canonical momenta \(p_a=\dot u_a\), one radial mode contributes

\[
J_{An,z}=2(u_{An,c}p_{An,s}-u_{An,s}p_{An,c})
=4\Omega\left[\frac{3c_{An}GM_B}
{2\sqrt2R^3(\omega_{An}^2-4\Omega^2)}\right]^2.
\tag{8}
\]

This mode angular momentum belongs in the total conserved angular momentum even though the unperturbed stellar background is nonrotating. The same solution follows by making \(H-\Omega J_z\) stationary at fixed separation. Stationarity over mode momenta gives \(p_c=-2\Omega u_s\) and \(p_s=2\Omega u_c\), and stationarity over the rotating amplitudes gives the denominator \(\omega^2-4\Omega^2\).

## Orbital frequency including backreaction

Projection along the separation gives

\[
\begin{aligned}
Q_{A,nn}
&=\sum_n c_{An}\left[-\frac{u_{An,0}}{\sqrt6}
+\frac{u_{An,c}\cos2\phi+u_{An,s}\sin2\phi}{\sqrt2}\right]\\
&=\boxed{\frac{GM_B}{4R^3}\sum_n c_{An}^2
\left[\frac1{\omega_{An}^2}
+\frac3{\omega_{An}^2-4\Omega^2}\right]}.
\end{aligned}
\tag{9}
\]

It is independent of phase. The tangential projection \(Q_{A,n\phi}\) vanishes because the two rotating amplitudes follow the same phase. The axisymmetric component supplies the first term in the square brackets and must be retained.

For \(\mu=M_1M_2/(M_1+M_2)\), the circular radial equation is

\[
\mu R\Omega^2=\frac{GM_1M_2}{R^2}
+\frac{9G}{2R^4}\sum_A M_BQ_{A,nn}.
\tag{10}
\]

Substitution of (9) gives the required scalar equation

\[
\boxed{\Omega^2=\frac{G(M_1+M_2)}{R^3}
+\frac{9G^2}{8\mu R^8}
\sum_A M_B^2\sum_n c_{An}^2
\left[\frac1{\omega_{An}^2}
+\frac3{\omega_{An}^2-4\Omega^2}\right].}
\tag{11}
\]

The force in (10) is evaluated by differentiating the original interaction at fixed mode coordinates. Differentiating an interaction energy after substituting the forced amplitudes produces additional derivatives and is not the required orbit equation.

Equation (11) can have several roots and has poles at \(2\Omega=\omega_{An}\). For an initially ordinary circular binary, select the root continuously connected to \(\Omega=\sqrt{G(M_1+M_2)/R^3}\) as all couplings are scaled from zero to their target values. A root search must not bracket across a pole. If the continuation encounters a fold, a pole, or excessive displacement, the intended branch needs a different separation or a different physical preparation. Off-resonant branches can contain modes with \(2\Omega>\omega_{An}\), whose response changes sign. Exact resonance with nonzero coupling has no finite, undamped periodic particular solution.

The existence of this exact circular solution does not by itself prove linear stability to perturbations. That question requires a separate stability calculation.

## Adiabatic and unexcited initial data

When \(2|\Omega|\ll\omega_{An}\) for the retained modes, define the static deformability

\[
\lambda_A=\sum_n\frac{c_{An}^2}{2\omega_{An}^2}.
\tag{12}
\]

Equations (4) and (9) reduce to

\[
u_{An,a}=-\frac{c_{An}}{2\omega_{An}^2}E_{A,a},\qquad
Q_{A,ij}=-\lambda_AE_{A,ij},\qquad
Q_{A,nn}=\frac{2GM_B\lambda_A}{R^3}.
\tag{13}
\]

In this limit the axisymmetric term contributes one quarter of \(Q_{A,nn}\), and the rotating terms contribute three quarters. The orbital equation becomes

\[
\Omega^2=\frac{G(M_1+M_2)}{R^3}
+\frac{9G^2}{\mu R^8}
\left(M_2^2\lambda_1+M_1^2\lambda_2\right).
\tag{14}
\]

This equals the circular-orbit condition from

\[
U(R)=-\frac{GM_1M_2}{R}
-\frac{3G^2}{2R^6}\left(M_2^2\lambda_1+M_1^2\lambda_2\right),
\]

which checks the attractive sign and the numerical coefficient of the tide-induced frequency shift.

Three initial preparations have different physical content.

| Preparation | Mode data | Consequence |
|---|---|---|
| Unexcited modes at finite separation | \(u=\dot u=0\) | The tide begins exciting free oscillations immediately. Point-mass circular orbital velocity does not keep the coupled system exactly circular. |
| Instantaneous static tide | \(u=-cE/(2\omega^2)\) | A rotating orbit also requires \(\dot u=-c\dot E/(2\omega^2)\) for adiabatic tracking. Setting all mode velocities to zero introduces an additional velocity mismatch. Even with tracking velocities, the exact rotating amplitude differs by the \(\omega^2-4\Omega^2\) denominator. |
| Forced circular state | Equations (6), (7), and the frequency from (11) | The retained conservative equations have an exactly circular solution with no freely chosen homogeneous modes. |

Here unexcited modes means vanishing initial amplitudes. It does not mean \(\omega=0\). A truly zero-frequency mode cannot be inserted into the static or circular formulas containing \(\omega^{-2}\).

For an encounter started at a large finite distance, unexcited initial data describe a specific finite-time preparation. Decreasing their difference from an asymptotically unexcited encounter requires increasing the starting separation or supplying the small accumulated incoming response.

## Numerical algebra check

I checked the STF Gram matrix, tidal projections, mode equations, zero tangential quadrupole, and full Cartesian orbit force at 29 phases in \([0,2\pi]\). This was a direct evaluation of the analytical solution, not a time-integration or stability test.

The dimensionless test used \(G=1\), \((M_1,M_2)=(1,0.8)\), \(R=4\), star 1 modes \((\omega,c)=(0.6,0.5),(1.3,0.3)\), and star 2 mode \((\omega,c)=(0.75,0.45)\). A pole-free scalar root search gave

\[
\Omega=0.16819317396477357,\qquad
\Omega_{\rm Kepler}=0.16770509831248423.
\]

| Quantity | Maximum absolute residual |
|---|---|
| Tidal projections in (1) | \(6.94\times10^{-18}\) |
| Mode equations in (2) | \(2.61\times10^{-18}\) |
| Cartesian orbital force versus \(-\mu R\Omega^2\boldsymbol n\) | \(6.94\times10^{-18}\) |
| \(Q_{A,n\phi}\) | \(1.74\times10^{-18}\) |

The STF Gram matrix agrees with the identity to \(2.22\times10^{-16}\). All residuals are floating-point roundoff for this test.

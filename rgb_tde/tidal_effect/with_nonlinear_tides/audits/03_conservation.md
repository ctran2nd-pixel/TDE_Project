# Audit 03 — Energy and angular momentum

The proposed conservative equations pass this audit. The mode angular momentum has the stated positive sign and the coefficient (16\pi/15). All conclusions below assume constant stellar background data, undamped modes, a fixed inertial Cartesian basis, and the monopole–quadrupole coupling retained in the proposed action.

The original source inspected was `inspection/PerTDE-main/TDECalculator.py`, including `_compute_overlaps`, `_compute_greens_functions`, `_compute_mode_amplitudes`, and `_compute_tidal_energy`. This audit made no changes to shared code.

## Action and mode normalization

For real symmetric trace-free tensors (q_{An,ij}), write

\[
L=\frac{\mu}{2}\dot R_i\dot R_i+\frac{GM_1M_2}{R}
+\frac{4\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
 \left(\dot q_{An,ij}\dot q_{An,ij}-\omega_{An}^2q_{An,ij}q_{An,ij}\right)
-\frac12\sum_AQ_{A,ij}E_{A,ij},
\]

with

\[
Q_{A,ij}=\frac{16\pi}{15}M_AR_A^2\sum_nD_{An}q_{An,ij},
\qquad
E_{A,ij}=\frac{GM_B}{R^3}(\delta_{ij}-3n_in_j),
\qquad B\ne A.
\]

The Euler–Lagrange equation is

\[
\ddot q_{An,ij}+\omega_{An}^2q_{An,ij}
=-\frac{D_{An}}{N_{An}}E_{A,ij}.
\]

The full matrix contraction includes both off-diagonal entries. Thus (q_{ij}q_{ij}=q_{xx}^2+q_{yy}^2+q_{zz}^2+2q_{xy}^2+2q_{xz}^2+2q_{yz}^2). This convention matches the original source's `2 * Q_xy * dE_xy` term.

## Instantaneous energy balance

The three contributions to the conserved energy are

\[
E_{\rm orb}=\frac{\mu}{2}\dot R_i\dot R_i-\frac{GM_1M_2}{R},
\]

\[
E_{\rm mode}=\frac{4\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\left(\dot q_{An,ij}\dot q_{An,ij}+\omega_{An}^2q_{An,ij}q_{An,ij}\right),
\]

\[
E_{\rm int}=\frac12\sum_AQ_{A,ij}E_{A,ij}.
\]

Differentiating the mode energy and using its equation of motion gives

\[
\begin{aligned}
\dot E_{\rm mode}
&=\frac{8\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\dot q_{An,ij}(\ddot q_{An,ij}+\omega_{An}^2q_{An,ij})\\
&=-\frac{8\pi}{15}\sum_{A,n}M_AR_A^2D_{An}\dot q_{An,ij}E_{A,ij}
=-\frac12\sum_A\dot Q_{A,ij}E_{A,ij}.
\end{aligned}
\]

The orbital force is evaluated at fixed mode coordinates,

\[
F_i^{\rm tidal}=-\frac12\sum_AQ_{A,jk}\partial_iE_{A,jk},
\]

so that

\[
\dot E_{\rm orb}=\dot R_iF_i^{\rm tidal}
=-\frac12\sum_AQ_{A,ij}\dot E_{A,ij}.
\]

The interaction contribution obeys

\[
\dot E_{\rm int}=\frac12\sum_A
\left(\dot Q_{A,ij}E_{A,ij}+Q_{A,ij}\dot E_{A,ij}\right).
\]

Consequently,

\[
\dot E_{\rm orb}+\dot E_{\rm mode}+\dot E_{\rm int}=0.
\]

For general initial mode amplitudes, the cumulative-work identity is

\[
E_{\rm mode}(t)=E_{\rm mode}(t_0)
+\frac12\sum_A\int_{t_0}^{t}Q_{A,ij}\dot E_{A,ij}\,dt'
-\frac12\sum_A[Q_{A,ij}E_{A,ij}]_{t_0}^{t}.
\]

The original source's `TidalEnergy` equals (E_{\rm mode}(t)) in the continuum limit for its zero-amplitude, zero-velocity initial data. It omits the general initial-energy and initial-interaction terms because both vanish in that setup. A binary initialized with a finite equilibrium tide should compute its mode energy directly from (q,\dot q), or restore those initial terms.

## Noether angular momentum

Under an active infinitesimal spatial rotation,

\[
\delta q_{ij}=\delta\theta_k
\left(\epsilon_{ikl}q_{lj}+\epsilon_{jkl}q_{il}\right).
\]

The canonical variation of the kinetic term is

\[
\frac{\partial L}{\partial\dot q_{An,ij}}
=\frac{8\pi}{15}M_AR_A^2N_{An}\dot q_{An,ij}.
\]

Using symmetry of (q\) and \(\dot q\), both tensor indices contribute equally to the rotation charge. Thus

\[
J_{{\rm mode},k}
=\frac{16\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\epsilon_{kij}q_{An,i\ell}\dot q_{An,j\ell}.
\]

The total angular momentum is

\[
\boldsymbol J_{\rm tot}=\mu\boldsymbol R\times\dot{\boldsymbol R}
+\boldsymbol J_{\rm mode}.
\]

Its exchange law follows directly from the equations of motion,

\[
\begin{aligned}
\dot J_{{\rm mode},k}
&=\frac{16\pi}{15}\sum_{A,n}M_AR_A^2N_{An}
\epsilon_{kij}q_{An,i\ell}\ddot q_{An,j\ell}\\
&=-\sum_A\epsilon_{kij}Q_{A,i\ell}E_{A,j\ell}
=-\sum_A\frac{3GM_B}{R^3}
\left[\boldsymbol n\times(Q_A\boldsymbol n)\right]_k.
\end{aligned}
\]

The terms (\epsilon_{kij}\dot q_{i\ell}\dot q_{j\ell}) and (\epsilon_{kij}q_{i\ell}q_{j\ell}) vanish because the contracted matrices are symmetric. The orbital force from the stated action is

\[
\boldsymbol F^{\rm tidal}
=\frac{3G}{R^4}\sum_AM_B
\left[Q_A\boldsymbol n-\frac52(\boldsymbol n\cdot Q_A\boldsymbol n)\boldsymbol n\right].
\]

It gives the opposite torque,

\[
\dot{\boldsymbol J}_{\rm orb}
=\boldsymbol R\times\boldsymbol F^{\rm tidal}
=\sum_A\frac{3GM_B}{R^3}\boldsymbol n\times(Q_A\boldsymbol n)
=-\dot{\boldsymbol J}_{\rm mode}.
\]

For planar motion, (\dot J_{{\rm orb},z}=3G\sum_AM_BQ_{A,n\phi}/R^3), agreeing with the prior formalism.

## Rotating tensor check

Consider one free mode, with real amplitude (a\), frequency \(\omega>0\), and

\[
q(t)=a\begin{pmatrix}
\cos\omega t&\sin\omega t&0\\
\sin\omega t&-\cos\omega t&0\\
0&0&0
\end{pmatrix}.
\]

The principal axes rotate counterclockwise at angular speed \(\omega/2\). The contractions are

\[
q_{ij}q_{ij}=2a^2,
\qquad
\dot q_{ij}\dot q_{ij}=2a^2\omega^2,
\qquad
\epsilon_{zij}q_{i\ell}\dot q_{j\ell}=2a^2\omega.
\]

Therefore

\[
E_{\rm mode}=\frac{16\pi}{15}MR_\star^2Na^2\omega^2,
\qquad
J_{{\rm mode},z}=\frac{32\pi}{15}MR_\star^2Na^2\omega,
\qquad
\frac{J_{{\rm mode},z}}{E_{\rm mode}}=\frac{2}{\omega}.
\]

This confirms both the positive sign for a counterclockwise (m=2\) wave and the factor of two from tensor rank. Replacing \(\sin\omega t\) by \(-\sin\omega t\) reverses angular momentum while preserving energy.

## Numerical algebra verification

I evaluated 1000 random STF mode tensors, velocities, orbital positions, and orbital velocities using the analytic force, the analytic tidal-field derivative, and the mode equation. I also compared the explicit Noether variation with the proposed angular-momentum formula. The largest absolute residuals in double precision were

| Identity | Maximum absolute residual |
|---|---:|
| \(\dot E_{\rm orb}+\dot E_{\rm mode}+\dot E_{\rm int}\) | \(1.95\times10^{-14}\) |
| \(\dot{\boldsymbol J}_{\rm orb}+\dot{\boldsymbol J}_{\rm mode}\) | \(9.69\times10^{-14}\) |
| Noether variation minus explicit \(J_z\) | \(1.78\times10^{-14}\) |

For the rotating example with \((4\pi/15)MR_\star^2N=0.7\), \(a=0.3\), and \(\omega=1.4\), the direct numerical contractions gave \(E=0.4939199999999999\), \(J_z=0.7056\), and \(J_z/E=1.4285714285714288=2/\omega\) to rounding accuracy. These checks verify algebraic implementation formulas. They are not trajectory integration or convergence tests.

## Implementation consequences

1. Include \(E_{\rm int}\) in every finite-separation conservation diagnostic. At finite times, \(\Delta E_{\rm orb}=-\Delta E_{\rm mode}-\Delta E_{\rm int}\). The simpler relation follows only when interaction energies at both endpoints are negligible or explicitly subtracted.
2. Use full tensor contractions, an orthonormal STF basis, or the correct metric for five independent components. With \(q_{zz}=-q_{xx}-q_{yy}\), the diagonal kinetic metric is not Euclidean in \((q_{xx},q_{yy})\).
3. Retaining whole \(\ell=2\) multiplets for each radial mode preserves rotational invariance under mode truncation. A planar truncation with \(q_{xz}=q_{yz}=0\) supports the planar symmetry and \(J_z\) diagnostic.
4. A tensor aligned with the companion at every instant has zero tidal torque. A stationary forced circular solution can still carry mode angular momentum, because its tensor rotates in the inertial frame and has nonzero \(\dot q\). Setting that derivative to zero initializes additional free oscillations.
5. A negative osculating orbital energy during close passage is insufficient by itself to identify completed capture. Evaluate the outgoing state when the interaction contribution is small, or retain the full energy decomposition explicitly. Stored mode energy can return to the orbit on later passages in the conservative model.

If damping is later introduced as \(2\gamma_{An}\dot q_{An}\), the modified balances are

\[
\dot E_{\rm tot}=-\frac{16\pi}{15}\sum_{A,n}M_AR_A^2N_{An}\gamma_{An}\dot q_{An,ij}\dot q_{An,ij},
\]

\[
\dot{\boldsymbol J}_{\rm tot}=-2\sum_{A,n}\gamma_{An}\boldsymbol J_{{\rm mode},An}.
\]

The removed energy and angular momentum require explicit heat and spin reservoirs if the expanded model is to conserve them. A nonrotating stellar background remains an approximation once deposited spin becomes dynamically important.

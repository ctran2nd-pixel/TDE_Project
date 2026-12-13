# Audit 29: angular momentum of canonical STF modes

Status: passed. No shared solver changes are required. This audit checks the rotational representation, its factor of two, the sign of prograde mode angular momentum, multimode summation, and instantaneous torque balance. It does not independently establish the stellar eigenfunction normalization or validate long integrations.

## Noether derivation

For one radial-order mode, the canonical STF tensors have oscillator Lagrangian

\[
L_n=\tfrac12\dot u_{ij}\dot u_{ij}-\tfrac12\omega_n^2u_{ij}u_{ij},
\qquad p_{ij}=\dot u_{ij}.
\]

The five basis tensors are orthonormal under the full Cartesian contraction. Off-diagonal entries appear twice in that contraction, already accounted for by the basis normalization. No additional factor may be introduced when translating between the five real coefficients and the Cartesian tensor.

Under an infinitesimal active rotation about axis \(k\),

\[
\delta u_{ij}=\delta\theta_k
\left(\epsilon_{ik\ell}u_{\ell j}
+\epsilon_{jk\ell}u_{i\ell}\right).
\]

Contracting the variation with \(p_{ij}\) gives

\[
J_{n,k}=2\epsilon_{kij}u_{i\ell}p_{j\ell}.
\]

The factor of two follows from rotating both tensor indices. Summation over different radial orders and both stars is additive. The implementation

```python
2*np.sum(np.cross(um, pm, axis=2), axis=3)
```

crosses the Cartesian row vectors at each fixed column and sums over columns. It therefore implements the displayed formula. Cross terms between distinct radial modes do not belong in the canonical angular momentum.

With the canonical transformation used in the solver,
\(u=\operatorname{sgn}(D)\sqrt{K}\,q\),
\(K=(8\pi/15)M R_*^2N\), the same expression becomes

\[
J_{n,k}=\frac{16\pi}{15}MR_*^2N
\epsilon_{kij}q_{i\ell}\dot q_{j\ell}.
\]

Thus absorbing the overlap sign into the canonical coordinates does not change angular momentum.

## Helicity and sign

Write the planar STF tensors as
\(T_+=\operatorname{diag}(1,-1,0)/\sqrt2\) and
\(T_\times=(\hat x\hat y+\hat y\hat x)/\sqrt2\).
For a free prograde circularly polarized mode,

\[
u=A[\cos(\omega t)T_++\sin(\omega t)T_\times],
\qquad p=\dot u.
\]

The physical principal axes rotate through angle \(\omega t/2\) in the positive \(xy\) sense. Direct contraction gives

\[
E_n=A^2\omega^2,\qquad J_{n,z}=2A^2\omega,
\qquad \frac{J_{n,z}}{E_n}=\frac{2}{\omega}.
\]

Reversing the polarization changes the sign of \(J_z\) and leaves energy unchanged. A pure axisymmetric mode \(u=a(t)\operatorname{diag}(-1,-1,2)/\sqrt6\) has zero angular momentum for arbitrary \(a\) and \(\dot a\). The relation \(J_z/E=2/\omega\) applies to a free, pure circular polarization. It need not hold for a tidally forced state, a mixture of polarizations, or an instantaneous sum of different radial orders.

## Orbit–mode torque cancellation

For \(\dot p=-\omega^2u-c\mathcal E/2\) and \(Q=cu\), the symmetric products \(p_{i\ell}p_{j\ell}\) and \(u_{i\ell}u_{j\ell}\) vanish after contraction with \(\epsilon_{kij}\). Therefore

\[
\dot J_{A,k}=-\epsilon_{kij}Q_{A,i\ell}\mathcal E_{A,j\ell}.
\]

Using the solver's tidal-tensor convention,
\(\mathcal E_A=GM_B R^{-3}(I-3nn)\), yields

\[
\dot{\boldsymbol J}_A
=-\frac{3GM_B}{R^3}\,\boldsymbol n\times(Q_A\boldsymbol n).
\]

The implemented orbital force has torque

\[
\dot{\boldsymbol L}_{\rm orb}
=\frac{3G}{R^3}\sum_A M_B\,\boldsymbol n\times(Q_A\boldsymbol n),
\]

so the full three-dimensional total angular momentum is conserved instantaneously. The monopole force and the radial part of the quadrupolar force exert no orbital torque.

## Numerical evidence

The adjacent `29_mode_angular_momentum_check.py` is reproducible from any working directory. It loads the 0.15 and 1 solar-mass stars, giving 44 radial modes and all five STF components for each. It tests 60 seeded random, nonplanar orbit–mode states with arbitrary canonical amplitudes and momenta. The reference contractions use explicit Levi-Civita sums and matrix rotation generators independently of the diagnostic's `np.cross` calculation.

| Check | Result |
|---|---:|
| Maximum relative diagnostic error against explicit index sum | \(7.74\times10^{-16}\) |
| Maximum relative Noether-generator error | \(7.73\times10^{-16}\) |
| Maximum relative instantaneous torque imbalance | \(6.34\times10^{-13}\) |
| Prograde \(J_z/E\), calculated | 0.28411085635217354 |
| Expected \(2/\omega\) in code time units | 0.28411085635217360 |
| Retrograde \(J_z/E\) | −0.28411085635217354 |
| Axisymmetric multimode angular momentum | exactly zero |

The torque comparison retains the full oscillator force on the mode side. The small remaining residual includes floating-point cancellation of the restoring-force contribution. The independent orbital reference uses the noncentral torque directly, avoiding subtraction of the much larger central acceleration.

All five components of a given nonrotating radial mode share one frequency in this model. This degeneracy is required for the rotationally invariant free oscillator used in the derivation. A future rotating-background extension must revisit the Hamiltonian and spin reservoir before introducing component-dependent frequencies. Current tidal angular momentum is carried by the resolved oscillations, with no separately evolved equilibrium spin.

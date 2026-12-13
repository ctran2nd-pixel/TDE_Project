# Reviewer 10/64: STF basis and tensor dynamics

**Verdict: PASS.** Inspected the actual `BASIS`, `tidal_components`, `quadrupoles`, `acceleration`, `rhs`, and angular-momentum construction in `PerTDE-binary/binary_tides.py`. No source change is required for these items.

The five matrices are real, symmetric, trace-free, and orthonormal under full Cartesian contraction. They satisfy

\[
 B^a_{ij}B^b_{ij}=\delta^{ab},\qquad
 \sum_a B^a_{ij}B^a_{kl}
 =\frac12(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})
 -\frac13\delta_{ij}\delta_{kl}.
\]

Thus five scalar canonical coordinates per radial mode preserve the full physical quadrupole, including both off-plane components. The factor `1/sqrt(2)` on symmetric off-diagonal entries correctly accounts for their double appearance in tensor contractions.

Projection of the tidal field gives `-3 n_i B^a_ij n_j/r^3`: the identity part vanishes because the basis is trace-free. Reconstruction reproduces the full tensor `M_B (delta_ij - 3 n_i n_j)/r^3`.

The implemented acceleration equals `-grad_R U / mu` at fixed modal coordinates for

\[
U=-M_1M_2/r+\tfrac12\sum_A Q_{A,ij}E_{A,ij}.
\]

The sum over the companion masses and the coefficient `5/2` are correct. Rotating both orbit and reconstructed modal tensors gives the rotated force. The mode angular-momentum derivative cancels the orbital torque.

The planar invariant subspace requires `R_z=V_z=0` and vanishing `xz,yz` coordinates and momenta (basis indices 3 and 4). Its derivatives vanish exactly in the tested state. The surviving three coordinates represent the axisymmetric component and the two real rotating quadrupole components. A nonzero `xz` quadrupole produces an out-of-plane orbital force, as required; evolving all five components therefore supports general three-dimensional initial data.

Focused checks used unequal synthetic masses, five total radial modes, random mode coordinates, and a generic nonplanar separation. Results:

| Check | Maximum absolute error |
|---|---:|
| Basis symmetry and trace | 0 |
| Basis orthonormality | 2.22e-16 |
| Completeness projector | 1.67e-16 |
| Tidal tensor reconstruction | 2.78e-17 |
| Force against fourth-order centered potential gradient | 5.86e-13 |
| Rotational covariance of force | 5.55e-17 |
| Planar out-of-plane derivatives | 0 |
| Total orbital plus modal torque | 1.90e-15 |

Force-gradient relative error was 3.53e-12. The derivative check used step size 1e-4. These are algebra and instantaneous-vector-field checks; long-time integration is outside this review's scope.

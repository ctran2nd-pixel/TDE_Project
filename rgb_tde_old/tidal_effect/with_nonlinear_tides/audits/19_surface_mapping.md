# Review 19 — Surface displacement mapping

The canonical-variable conversion and the surface displacement formula in `binary_tides.py` agree with the original PerTDE equatorial map. The current 14-direction maximum is a sampled lower bound. The spherical contact event uses the undeformed stellar radii. Both demonstrations remain well separated under a conservative deformation bound at all saved output times.

This review inspected `binary_tides.py`, `build_stellar_models.py`, `legacy/TDECalculator.py`, and both existing `results/*_initial.npz` outputs. It made no solver edits.

## Conversion from canonical variables

For each star and radial mode, define the positive normalization already used in the code by

\[
\mathcal N_n=\sqrt{\frac{8\pi}{15}MR_\star^2N_n}.
\]

The canonical STF coordinate and the original PerTDE coordinate satisfy

\[
u_{n,ij}=\operatorname{sgn}(D_n)\mathcal N_n q_{n,ij},
\qquad
q_{n,ij}=\frac{\operatorname{sgn}(D_n)}{\mathcal N_n}u_{n,ij}.
\]

Here `sign(0)=+1` is a permissible convention for an uncoupled mode. The solver reconstructs the tensors with `u_nij = sum_a u_na BASIS_aij`. The orthonormal STF basis means that no further off-diagonal factor is needed.

The physical quadrupole then becomes

\[
Q_{ij}=\frac{16\pi}{15}MR_\star^2\sum_nD_nq_{n,ij}
=\sum_n c_nu_{n,ij},
\qquad
c_n=\sqrt{\frac{32\pi}{15}MR_\star^2\frac{D_n^2}{N_n}}\geq0.
\]

The same conversion maps the original forced-oscillator equation to

\[
\ddot u_{n,ij}+\omega_n^2u_{n,ij}=-\frac{c_n}{2}E_{ij}.
\]

Therefore, using nonnegative `c` in the dynamics requires restoring `sign(D)` before multiplying by the stored, signed eigenfunctions. The current `np.where(star.D < 0, -1., 1.)/norm` does this correctly. Omitting this factor would leave the quadrupole dynamics unchanged while corrupting the reconstructed stellar displacement. The demonstration model has overlaps of both signs.

Flipping the sign of a stored eigenfunction pair sends `D -> -D`, leaves `N` and `c` fixed, and sends `q -> -q`. The product `q xi_r` and the product `q xi_h` remain invariant. This is the required eigenfunction-sign invariance.

## Actual position map

At dimensionless stellar radius `x`, write the two symmetric trace-free tensors

\[
A_{ij}(x,t)=\sum_nq_{n,ij}(t)\xi_{r,n}(x),
\qquad
B_{ij}(x,t)=\sum_nq_{n,ij}(t)\xi_{h,n}(x).
\]

The stellar displacement is

\[
\frac{\boldsymbol\xi(x,\boldsymbol n,t)}{R_\star}
=(\boldsymbol n^TA\boldsymbol n)\boldsymbol n
+2\left[B\boldsymbol n-(\boldsymbol n^TB\boldsymbol n)\boldsymbol n\right],
\qquad |\boldsymbol n|=1.
\]

The world-coordinate position used for a physical figure is

\[
\boldsymbol X_A=\boldsymbol z_A+R_A\left[x\boldsymbol n+
(\boldsymbol n^TA\boldsymbol n)\boldsymbol n
+2\left(B\boldsymbol n-(\boldsymbol n^TB\boldsymbol n)\boldsymbol n\right)\right].
\]

The matrices `A` and `B` in this equation belong to star `A`. The displacement is dimensionless inside the square brackets. Multiplication by the stellar radius is necessary when combining the curve with the orbital positions in solar-radius units. Original PerTDE's returned `POS` is in units of its own stellar radius.

The equivalence to `equator_sample()` follows from

\[
\boldsymbol e_\theta\boldsymbol e_\theta^T+
\boldsymbol e_\phi\boldsymbol e_\phi^T=I-\boldsymbol n\boldsymbol n^T,
\qquad
\partial_\phi\boldsymbol n=\sin\theta\,\boldsymbol e_\phi.
\]

The legacy theta term and its phi term with the explicit `sin(theta)**2` denominator combine into the tangent projection `2(I-n n^T) B n`. The radial term is `(n^T A n)n`. The new tensor form also remains regular at the poles.

For planar initial data with `u_xz=u_yz=p_xz=p_yz=0`, the equator stays in the orbital plane. With

\[
\boldsymbol n=(\cos\alpha,\sin\alpha,0),
\qquad
\boldsymbol e_\phi=(-\sin\alpha,\cos\alpha,0),
\]

the surface curve is

\[
\boldsymbol X_A(\alpha,t)=\boldsymbol z_A+R_A
\left[\left(x_s+\boldsymbol n^TA\boldsymbol n\right)\boldsymbol n
+2(\boldsymbol e_\phi^TB\boldsymbol n)\boldsymbol e_\phi\right].
\]

Here `x_s=star.r[-1]`. The supplied demonstration star has `x_s=0.9999980020101795`. The legacy equator routine samples radial cell centers. A surface-outline plot should use the outer-grid eigenfunctions directly, as the present diagnostics do.

The radial-only curve `R_A[1+n^T A n]n` represents the geometric surface to first perturbative order after a relabeling of angle. It does not retain the tangential motion of material markers. The complete expression above is the correct direct Lagrangian continuation of PerTDE.

## Angular maximum

The radial and tangent pieces are orthogonal, so the exact displacement norm within this linear displacement map obeys

\[
\frac{|\boldsymbol\xi|^2}{R_\star^2}
=(\boldsymbol n^TA\boldsymbol n)^2
+4\left[\boldsymbol n^TB^2\boldsymbol n-(\boldsymbol n^TB\boldsymbol n)^2\right].
\]

Evaluating this quantity on 14 directions gives a lower bound on the maximum over the sphere. It cannot certify small deformation or no contact on its own. Keeping the present name `surface_displacement_sampled` is accurate.

A robust numerical estimate can use a deterministic sphere grid, retain the best directions, and maximize the displayed expression continuously subject to `n.n=1`. Its ambient gradient is

\[
\nabla_n\frac{|\boldsymbol\xi|^2}{R_\star^2}
=4(\boldsymbol n^TA\boldsymbol n)A\boldsymbol n
+8B^2\boldsymbol n
-16(\boldsymbol n^TB\boldsymbol n)B\boldsymbol n.
\]

Multiple starting directions and angular-grid refinement reduce the risk of missing a local extremum. Such a procedure is still a numerical maximum estimate. A useful rigorously valid upper bound at each evaluated time is

\[
\max_{|n|=1}\frac{|\boldsymbol\xi|}{R_\star}
\leq
\sqrt{\|A\|_{\rm op}^{2}+
\left[\lambda_{\max}(B)-\lambda_{\min}(B)\right]^2}.
\]

To derive the second term, diagonalize `B` and regard `n_i^2` as nonnegative weights summing to one. The bracket `n^T B^2 n-(n^T B n)^2` is a variance on the interval between the smallest and largest eigenvalues. Its upper bound is one quarter of the squared interval width.

I evaluated 4096 Fibonacci-sphere directions at every existing saved time, then refined the best 30 time samples with constrained SLSQP. The continuous-direction maxima below refer only to the saved times.

| Quantity | Capture demonstration | Bound binary demonstration |
|---|---:|---:|
| Existing 14-direction maximum | 0.0762232922 | 0.0424567843 |
| 4096-direction maximum | 0.0764671362 | 0.0430078340 |
| Refined angular maximum estimate | 0.0764824781 | 0.0430123951 |
| Time of refined candidate in code units | 34.3654401 | 100.8378831 |
| Maximum spectral upper bound | 0.0914835216 | 0.0513727167 |
| Maximum absolute eigenvalue of radial `A` | 0.0764799859 | 0.0430123863 |

The legacy spherical-basis and new Cartesian formulas were also compared directly at a nonpolar, nonequatorial direction. Their absolute component residuals were `6.94e-18` for the capture state and `8.67e-19` for the binary state.

## Contact and validity

The present event `|R|-R_1-R_2=0` identifies contact of the undeformed reference spheres. Deformed stars may contact earlier. A conservative condition guaranteeing separated displaced surfaces at an evaluated time is

\[
R>\sum_{A=1}^{2}R_A(x_{s,A}+b_A),
\qquad
b_A=\sqrt{\|A_A\|_{\rm op}^2+
[\lambda_{\max}(B_A)-\lambda_{\min}(B_A)]^2}.
\]

This condition follows by enclosing each deformed surface in a sphere about its stellar center. Violation means that these enclosing spheres overlap, which is a reason to check the actual geometry or terminate conservatively. It is not itself proof of physical surface contact. A more precise no-contact condition uses the support functions of the two deformed surfaces along a separating direction.

For the saved capture times, the minimum conservative enclosing-sphere gap is `0.155244574 R_sun`. For the saved binary times, it is `0.276871778 R_sun`. The corresponding minimum gaps of the undeformed spheres are `0.184440920 R_sun` and `0.295325871 R_sun`. Thus correcting the contact interpretation does not invalidate either displayed run at its evaluated output times. These are sampled-time checks. A continuous-time guarantee requires evaluation during integration, sufficiently resolved dense-output extrema, or a temporal error bound.

A maximum surface displacement around `0.08 R_star` establishes a modest geometric perturbation for the capture example. It does not by itself bound the linearization error of the stellar fluid equations. The independent conditions include small displacement gradients throughout the star, absence of strongly nonlinear mode coupling, and adequate multipole truncation. In this encounter, `R_star/R_min` is about `1/3`, so spatial multipole truncation also needs to remain a stated model assumption. The results support the present linear quadrupole demonstration. No hydrodynamic accuracy percentage follows from the displacement diagnostic alone.

Recommended changes are to retain the clearly labeled sampled maximum, add the inexpensive spectral upper bound, document the reference-sphere contact event, and use the full vector surface map for figures and material markers. Numerical angular optimization is useful for a more precise reported maximum, while the spectral bound provides the stronger geometric check.

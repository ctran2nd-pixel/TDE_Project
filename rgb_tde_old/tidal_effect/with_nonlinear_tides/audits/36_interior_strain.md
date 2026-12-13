# Audit 36: interior displacement gradient and linearity diagnostic

The saved equal-mass examples have small bulk strain, but the capture reaches a sampled maximum principal strain of approximately **0.19** in the outer stellar layers. This is below order unity, yet it is large enough that the simulations should be described as predictions of a linear stellar-mode model. Small surface displacement alone does not validate linear hydrodynamics throughout a star.

For the dimensionless stellar radius \(x=r/R_*\), reconstruct

\[
\frac{\boldsymbol\xi}{R_*}
=\bigl(\boldsymbol n^T A(x)\boldsymbol n\bigr)\boldsymbol n
+2\left[B(x)\boldsymbol n-
\bigl(\boldsymbol n^T B(x)\boldsymbol n\bigr)\boldsymbol n\right],
\qquad
A=\sum_n\xi_{r,n}q_n,\quad B=\sum_n\xi_{h,n}q_n.
\]

Set \(C=A-2B\), \(c=\boldsymbol n^TC\boldsymbol n\), and \(P=I-\boldsymbol n\boldsymbol n^T\). The physical Cartesian displacement gradient is

\[
G_{ij}=\frac{\partial\xi_i}{\partial r_j}
=\left[\bigl(\boldsymbol n^TC'\boldsymbol n\bigr)\boldsymbol n
+2B'\boldsymbol n\right]_i n_j
+\frac{1}{x}\left[cI+2\boldsymbol n(C\boldsymbol n)^T+2B\right]_{ik}P_{kj}.
\]

The factors of \(R_*\) cancel. Primes are derivatives with respect to \(x\), not the physical radius. The script independently checks this expression against Cartesian finite differences of a synthetic displacement field, obtaining a maximum absolute difference of \(1.73\times10^{-10}\). It reports the largest absolute eigenvalue of the symmetric strain \(S=(G+G^T)/2\), together with the massweighted RMS Frobenius norm \(\langle S:S\rangle_M^{1/2}\).

| Case and selected saved time | Maximum sampled principal strain | Massweighted RMS strain | Maximum sampled absolute divergence |
|---|---:|---:|---:|
| Binary, minimum separation | 0.07548 | 0.03041 | 0.06246 |
| Binary, maximum surface displacement | 0.10336 | 0.03993 | 0.08767 |
| Binary, maximum mode energy | 0.10347 | 0.04017 | 0.08753 |
| Capture, minimum separation | 0.15591 | 0.06094 | 0.13107 |
| Capture, maximum surface displacement | 0.18836 | 0.07114 | 0.16176 |
| Capture, maximum mode energy | 0.18816 | 0.07078 | 0.16219 |

The table samples all 382 positive radial points and 384 approximately uniform angular directions. An angular refinement to 1536 directions for the strongest capture snapshot increases the sampled maximum to **0.18934**, a change of 0.52%. These are sampled extrema at three selected times per case, not rigorous maxima over angle or the entire trajectories. Identical stellar models and exactly equal mode histories make the first-star diagnostic applicable to both stars in these two examples.

The maxima occur at \(x=0.9980318\). At the strongest capture snapshot the maximum below \(x=0.9\) is 0.1256, and below \(x=0.99\) it is 0.1567. The final grid point has a lower sampled strain, 0.08778. Approximately 1.09% of the mass and solid-angle weighted sample has principal strain above 0.1, and none of the sampled points reaches 0.3 or 1. These fractions are quadrature diagnostics, not exact material boundaries.

The radial derivatives use `numpy.gradient` on the original nonuniform grid with second-order boundary differences. Changing the endpoint prescription to first order leaves the sampled maxima unchanged, since the maxima occur inside the grid. Keeping every other radial point changes the capture maximum from 0.188364 to 0.188336, about 0.015%. This is a sampling sensitivity check of the provided profiles, not a new stellar-model resolution study. The stellar grid ends at \(x=0.9999980\), so no external atmospheric extrapolation is used.

The exact center is omitted from the angular expression because of its explicit \(1/x\). Derivatives are computed with the central zero retained, then the positive-radius points are evaluated. The omitted region extends only to \(x=0.0029822\) and contributes approximately \(2.34\times10^{-7}\) of the mass under the same radial quadrature. The regular \(l=2\) profiles approach displacements proportional to \(x\) at the center, so the coordinate expression does not imply a physical singularity there.

This diagnostic does not test shocks, nonlinear mode coupling, evolving stellar structure, atmospheric escape, or mass transfer. It also does not establish accuracy of a tidal-capture threshold beyond the implemented linear quadrupole model. No solver changes were made.

Reproduce with `python audits/36_interior_strain.py` from the work folder, or run the script by its absolute path. The accompanying JSON contains snapshot indices, physical times, and sensitivity values.

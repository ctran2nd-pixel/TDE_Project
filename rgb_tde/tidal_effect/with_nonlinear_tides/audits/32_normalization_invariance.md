# Audit 32: arbitrary signed eigenfunction normalization

**Outcome: pass.** The canonical solver and physical displacement reconstruction are invariant under independent radial-mode normalization changes. A zero-overlap mode needs an explicit coordinate-sign qualification, described below. No solver modification is required.

The check used all 11 modes of `MAMS0p15Msun` and all 31 modes of `MAMS0p3Msun`, giving 42 radial modes and 210 real STF coordinates. Each mode was independently rescaled by a nonzero signed factor with magnitudes spanning \(10^{-3}\) to \(10^3\). Nine arbitrary nonplanar phase-space states exercised generic displacements, momenta, orbital positions, and velocities.

The transformed stellar fields were

\[
\xi_r' = a\xi_r,\qquad \xi_h'=a\xi_h,\qquad
D'=aD,\qquad N'=a^2N,\qquad \omega'=\omega.
\]

With \(K=(8\pi/15)MR_*^2N\), the physical mode amplitude obeys \(q'=q/a\). For nonzero overlap,

\[
u'=\operatorname{sgn}(aD)\sqrt{a^2K}\,q/a=u,
\qquad p'=p,
\qquad c'=c.
\]

The reconstructed displacement, quadrupole, tidal coupling, canonical Hamiltonian, equations of motion, and all diagnostics must therefore be unchanged at the same canonical state. The script checks these statements through the actual solver methods. Its independent displacement reconstruction samples five radial mesh positions and 101 generic angular directions in each star, so the comparison is not limited to the solver's surface-direction sample.

| Case | Largest relative discrepancy across the checks | Result |
|---|---:|---|
| Signed rescaling of all 42 actual data modes | \(5.51\times10^{-16}\) | Pass |
| Four synthetic zero-overlap modes, with the required state transformation | \(8.34\times10^{-16}\) | Pass |

The comparison includes `coupling`, `lambda_static`, the complete RHS, full vector displacements, adiabatic initial states, and every diagnostic returned by `BinaryTideCalculator.diagnostics`. Relative discrepancies are normalized by the maximum absolute magnitude of the compared array. The numerical acceptance threshold is \(10^{-12}\).

For a mode with exactly \(D=0\), the code deliberately chooses \(\operatorname{sgn}(0)=+1\) to keep the displacement transformation invertible. A negative eigenfunction rescaling then requires

\[
u'=\operatorname{sgn}(a)u,\qquad
p'=\operatorname{sgn}(a)p.
\]

The mode remains unforced because \(c=0\). This paired sign change is a canonical coordinate transformation. The RHS transforms covariantly, and the physical displacement and all diagnostics remain invariant. Holding the canonical amplitude of a freely excited zero-overlap mode fixed during a negative eigenfunction rescaling would represent a different displacement field. Zero initial amplitudes remain zero, so the default initially unexcited zero-overlap mode has no ambiguity. The synthetic test replaces selected overlaps by zero only to exercise this coordinate convention, and does not claim those altered overlaps were obtained from the unmodified stellar integrals.

`THEORY.md` agrees with the normalization and canonical formulas. Its statement that the physical displacement is unchanged assumes the paired transformation \(q'=q/a\). The zero-overlap paragraph can usefully state the canonical sign transformation above explicitly.

Mode orthogonality is a separate assumption. This audit verifies invariance under independent scalar rescalings of the supplied radial eigenfunctions. It does not establish the radial cross-mode orthogonality needed to write the internal kinetic and potential energies as sums of independent oscillators. Nor does it validate arbitrary mixtures of nondegenerate modes while holding a diagonal frequency matrix fixed.

Reproduction: run `python check_32_normalization_invariance.py` from this audit directory. The script supports its current sibling-project layout and an audit subdirectory inside the packaged project. Detailed machine-readable results are in `32_normalization_invariance.json`.

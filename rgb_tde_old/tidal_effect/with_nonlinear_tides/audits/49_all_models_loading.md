# Audit 49: complete bundled stellar-model and selector coverage

**PASS.** All 25 bundled models and all 794 supplied modes load consistently with `data/manifest.json`. All 125 combinations of stellar model and `all`, `f`, `g`, `p`, `none` selector pass exact-array checks against the relevant mask of the full model. No solver changes were needed.

The independent executable `49_all_models_loading.py` writes `49_all_models_loading.json`, which contains every model and selector's mode count, static deformability, finite-mode Love number, and solver state dimension. Run it with `python 49_all_models_loading.py` from this audit directory.

## Checks and measured errors

Each bundled file is present in the manifest and every manifest entry has a corresponding file. Mode-order lists, radial-grid lengths, mode counts, and repeated interface-grid-point counts agree exactly. Radial coordinates are nondecreasing, preserving the supplied density interfaces. Frequencies and norms are positive. Densities are nonnegative. All arrays are finite and have the expected dimensions, including zero-length mode selections.

The norm and overlap were independently reconstructed from the stored density, radial coordinate, and eigenfunctions using

\[
N_n=\frac{R_*^3}{M_*}\int\rho(x)x^2[\xi_{r,n}^2+6\xi_{h,n}^2],dx,
\qquad
D_n=\frac{R_*^3}{M_*}\int\rho(x)x^3[\xi_{r,n}+3\xi_{h,n}],dx.
\]

The maximum relative norm reconstruction error is $6.66\times10^{-16}$ and maximum absolute overlap reconstruction error is $2.78\times10^{-17}$. The largest $|4\pi N_n-1|$ is $4.11\times10^{-15}$. The overlaps have arbitrary signs set by eigenfunction phases. There are 171 negative overlaps and no zero overlaps, so positivity of $D_n$ is neither expected nor imposed.

For each selector, independently evaluating

\[
\lambda=\frac{16\pi}{15}M_*R_*^2\sum_n\frac{D_n^2}{N_n\omega_n^2},
\qquad
k_2=\frac{3\lambda}{2R_*^5}
\]

agrees with the implementation to a maximum relative error of $6.66\times10^{-16}$. Full and f-mode-only $k_2$ values agree with the manifest. The disjoint f/g/p sums reproduce both the full mode count and full static deformability.

Every model-selector pair was combined with a fixed `MAMS0p15Msun` f-mode star. At a nonplanar position and velocity, both zero-mode and adiabatic initial data were constructed and the right-hand side evaluated. All 250 states and derivatives are finite and correctly shaped. A two-state diagnostics call for each of the 125 pairs also returns finite values throughout. This is input and interface coverage, not a substitute for long trajectory tests of all stellar models.

`MAMS0p15Msun` has no supplied g modes. Its g selector correctly returns `(0,)` mode arrays and `(0, 383)` eigenfunction arrays, zero deformability, a valid solver state, and finite diagnostics when paired with the fixed companion. All `none` selections behave analogously.

## Mode partition

| Model | all | f | g | p |
|---|---:|---:|---:|---:|
| MAMS0p15Msun | 11 | 1 | 0 | 10 |
| MAMS0p3Msun | 31 | 1 | 20 | 10 |
| MAMS0p4Msun | 31 | 1 | 20 | 10 |
| MAMS0p5Msun | 31 | 1 | 20 | 10 |
| MAMS0p7Msun | 31 | 1 | 20 | 10 |
| MAMS0p85Msun | 31 | 1 | 20 | 10 |
| MAMS1Msun | 33 | 1 | 20 | 12 |
| MAMS1p1Msun | 33 | 1 | 20 | 12 |
| MAMS1p2Msun | 33 | 1 | 20 | 12 |
| MAMS1p4Msun | 34 | 1 | 20 | 13 |
| MAMS1p6Msun | 33 | 1 | 20 | 12 |
| MAMS1p8Msun | 33 | 1 | 20 | 12 |
| MAMS2Msun | 33 | 1 | 20 | 12 |
| MAMS2p5Msun | 33 | 1 | 20 | 12 |
| MAMS3Msun | 33 | 1 | 20 | 12 |
| MAMS3p5Msun | 33 | 1 | 20 | 12 |
| MAMS4Msun | 33 | 1 | 20 | 12 |
| MAMS4p5Msun | 33 | 1 | 20 | 12 |
| MAMS5Msun | 33 | 1 | 20 | 12 |
| MAMS5p5Msun | 33 | 1 | 20 | 12 |
| MAMS6Msun | 33 | 1 | 20 | 12 |
| MAMS6p5Msun | 33 | 1 | 20 | 12 |
| MAMS7Msun | 33 | 1 | 20 | 12 |
| MAMS7p5Msun | 33 | 1 | 20 | 12 |
| MAMS8Msun | 33 | 1 | 20 | 12 |

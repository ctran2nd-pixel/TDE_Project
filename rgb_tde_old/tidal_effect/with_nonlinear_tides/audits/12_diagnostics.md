# Reviewer 12: diagnostics tensor shapes, energies, angular momenta, and displacement

Scope: independent inspection of `PerTDE-binary/binary_tides.py`, chiefly `diagnostics()`, plus executable comparisons with direct 3-by-3 tensor contractions. No source files were changed.

## Result

The energy, interaction, quadrupole, and angular-momentum diagnostics pass the tested full-tensor comparisons. The `np.cross(..., axis=2)` expression has the intended sign and tensor axes. Empty mode collections and a single output time work. A minor zero-overlap edge defect was found in the surface reconstruction; it does not affect the supplied stellar files.

## Executed checks

Using NumPy random generator seed 12064, seven random three-dimensional states were tested for each of the following mode selections. The stars were MAMS0p15Msun and MAMS1Msun.

| Modes | Total modes | Maximum total-energy discrepancy | Maximum mode-angular-momentum discrepancy | Maximum instantaneous total-angular-momentum derivative |
|---|---:|---:|---:|---:|
| f, f | 2 | 2.78e-17 | 1.09e-19 | 3.56e-18 |
| all, all | 44 | 3.56e-15 | 3.47e-18 | 8.40e-16 |
| none, all | 33 | 2.23e-16 | 3.47e-18 | 5.19e-17 |
| none, none | 0 | 6.94e-18 | 0 | 1.83e-18 |

All diagnostic arrays were finite. Shapes were scalar quantities `(nt,)`, per-star energies/displacement measures `(nt,2)`, angular momenta `(nt,3)`, and quadrupoles `(nt,2,3,3)`. The same shape checks passed for `nt=1`.

For each mode the independent calculation formed `U_ij = sum_a u_a BASIS[a, i, j]` and similarly `P_ij`. The direct reference expressions were:

- Mode energy: one half of `P:P + omega**2 U:U`.
- Stellar quadrupoles: sum of `c U` over the modes of each star.
- Interaction energy: one half of the sum of `Q:E` for both stars, with `E_ij = M_companion (delta_ij - 3 n_i n_j)/r**3`.
- Mode angular momentum: `2 sum_mode sum_column cross(U[:,column], P[:,column])`.
- Orbital angular momentum: `mu cross(R,V)`.

These are independent of the diagnostics' compressed STF-component contractions. In particular, crossing over axis 2 and then summing axis 3 yields exactly the column-wise expression for mode angular momentum, with the correct sign.

An additional seed-12 random state checked the energy derivative analytically along `rhs()`. The three rates were `dE_orb = 1.0080816168e-9`, `dE_modes = 1.1154018475e-6`, and `dE_interaction = -1.1164099291e-6`. Their sum was `9.66e-18` in program units.

## Displacement normalization and signs

The mapping `q = sign(D) u / sqrt[(8 pi/15) M R_star^2 N]` correctly matches the canonical variables to the original PerTDE eigenfunctions when `D != 0`. Simultaneously reversing `D`, `xi_r`, and `xi_h` for every mode of one star left every diagnostic exactly unchanged in the numerical check.

The surface formula `xi/R_star = (n.radial.n)n + 2[horizontal.n - (n.horizontal.n)n]` agrees with the original spherical-coordinate reconstruction and has the appropriate factor of 2 in the horizontal term.

The RMS formula `sqrt(sum u^2/(M R_star^2))` follows from the angular integral `8 pi/15` and radial mode orthogonality. Direct integration of the stored radial eigenfunctions, including their small discretization-induced cross terms, gave fractional differences of `-2.86e-5` for MAMS1Msun and `+3.55e-4` for MAMS0p15Msun in one random all-mode state. This is the finite-grid orthogonality error of the supplied eigenfunctions, not an omitted dimensional factor.

The 14-direction surface maximum is explicitly a sampled maximum. It is a lower bound on the unrestricted angular maximum, and should retain its current `sampled` label in plots and validity summaries.

## Minor real edge defect

If an otherwise valid `Star` contains a mode with exactly `D=0`, its tidal forcing vanishes but an arbitrary initial excitation can still produce a physical displacement. The current `np.sign(D)` conversion returns zero for that mode and erases its surface displacement. Reproduction: take the f-mode MAMS0p15Msun object, set its `D` to zero, initialize `u[0,1]=0.01`, and pair it with a star using no modes. Diagnostics give nonzero RMS displacement `0.1394718` but zero surface displacement.

Recommended narrow fix: choose a nonzero gauge sign for zero overlap, such as `np.where(D < 0, -1., 1.)`. This leaves all nonzero-overlap cases unchanged. No supplied `.npz` model has any exactly zero `D`, so this issue does not change the requested demonstrations. The finding was immediately sent to the parent agent.

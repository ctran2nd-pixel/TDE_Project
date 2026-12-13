# Review 15: finite-start convergence of the capture encounter

The capture classification is robust to increasing the initial separation from 30 to 120 stellar radii. At the same outgoing separation of 120 stellar radii, changing the initial separation from 60 to 120 stellar radii changes the orbital binding energy by 0.0115%. The interaction energy there is only 9.52 parts per million of the orbital binding energy.

## Setup

- Both stars: `MAMS0p15Msun`, mass 0.15 solar masses, radius 0.18512622710448365 solar radii.
- All 11 quadrupolar radial modes of each star, orders 0 through 10, and all five STF components of each mode.
- Nominal point-mass pericenter: `3 Rstar`; incoming infinity speed: `0.02 sqrt(Mstar/Rstar)`.
- Initial separation: `R0/Rstar = 30, 60, 120`; initial mode coordinates and momenta zero.
- Solar code units: `G = Msun = Rsun = 1`; stellar dynamical time `tdyn = 0.20566306122613157`.
- Unmodified `BinaryTideCalculator.rhs`, `encounter_initial_state`, and `diagnostics`; SciPy DOP853 with `rtol=1e-10`, `atol=2e-13`, `max_step=0.25 tdyn`.
- All three runs terminate at the exact outgoing crossing of `R=120 Rstar`. Nonterminal outgoing events at 30 and 60 stellar radii give exact endpoint comparisons at those distances too. This separates incoming finite-start effects from outgoing interaction-energy effects.

## Fixed outgoing radius: 120 stellar radii

Energies below are in `G Msun^2 / Rsun`; mode energy sums both stars.

| Initial radius / Rstar | Outgoing orbital energy | Outgoing total mode energy | Outgoing interaction energy | Measured pericenter / Rstar |
|---:|---:|---:|---:|---:|
| 30 | -6.473382511791e-05 | 7.688707250566e-05 | 6.218317337730e-10 | 2.996001585675 |
| 60 | -6.476422045741e-05 | 7.691747471131e-05 | 6.149950758568e-10 | 2.996002173857 |
| 120 | -6.475676455491e-05 | 7.691001715638e-05 | 6.166388845091e-10 | 2.996002071522 |

The infinity orbital energy is `+1.2153869471612753e-5` in every run. The outgoing negative orbital energy therefore establishes first-passage tidal capture in this conservative dynamical-tide model.

Relative to the run starting at 120 stellar radii, the outgoing orbital binding energy changes by:

- Start at 30 stellar radii: 0.03542%.
- Start at 60 stellar radii: 0.01151%.

The changes are nonmonotonic, as expected for the small free oscillation seeded by setting the modes to zero at a finite incoming radius. Three start radii measure convergence over the tested interval; they do not establish a strict bound on the remaining difference from infinite-radius initial conditions.

## Fixed incoming radius: 120 stellar radii

| Outgoing radius / Rstar | Orbital energy | Mode energy | Interaction energy | Absolute interaction / orbital binding |
|---:|---:|---:|---:|---:|
| 30 | -6.475756573359e-05 | 7.685159071207e-05 | 5.984440183335e-08 | 9.24129886e-04 |
| 60 | -6.475672793091e-05 | 7.690151925262e-05 | 9.078064380817e-09 | 1.40187200e-04 |
| 120 | -6.475676455491e-05 | 7.691001715638e-05 | 6.166388845091e-10 | 9.52238563e-06 |

Between outgoing radii 60 and 120, the orbital energy changes by `3.6624e-11`, only `5.66e-7` of its binding magnitude. The mode energy changes more because its oscillatory interaction-energy contribution continues to decrease. Including the interaction term is essential for the conserved total energy, even though it does not affect the capture classification.

## Numerical accuracy and interpretation

The maximum absolute total-energy error over each full run is at most `3.03e-13`, about `4e-9` of the transferred energy. The maximum fractional total-angular-momentum error is below `1.99e-12`. The start-radius effect is therefore well resolved above integration error.

The `R0=60`, `Rout=60` result is `Eorb=-6.476418381431807e-5`. The existing `capture_initial.json` has `-6.476418381787252e-5`, differing by `3.6e-15`, despite the deliberately looser step cap here.

For intuition, the adiabatic oscillator energy missing from zero-mode initialization scales as `R0^-6`, while its interference with the subsequently excited free oscillation can change the final energy at order `R0^-3`. Oscillatory convergence, rather than a strictly monotonic sequence, is consequently reasonable.

The total conserved energy remains positive. This calculation demonstrates binding of the outgoing orbit after the first encounter; later pericenter passages can return mode energy to the orbit. Permanent retention is a separate question in the undamped model.

## Reproducible data

- `15_finite_start.py`: audit runner; source solver unchanged.
- `15_finite_start.json`: solver SHA-256, full settings, and all nine exact outgoing event diagnostics.
- `15_finite_start.csv`: same nine event diagnostics in tabular form.
- `15_finite_start_R0_30.npz`, `15_finite_start_R0_60.npz`, `15_finite_start_R0_120.npz`: 1,201 saved states and diagnostic samples per run.

Recommendation: use an incoming start at least 60 stellar radii for this example and report the 60-to-120 difference (0.0115%) as the measured finite-start sensitivity. Use the common outgoing radius of 120 stellar radii when reporting asymptotic energy transfer.

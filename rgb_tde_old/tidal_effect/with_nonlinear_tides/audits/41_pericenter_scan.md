# Audit 41. Pericenter dependence of a tidal encounter

The three tested encounters transfer less energy into stellar modes as the nominal pericenter increases. The `3 Rstar` encounter is bound after the first passage. The `3.5 Rstar` and `4 Rstar` encounters remain unbound at the outgoing measurement radius.

Both components use the `MAMS0p15Msun` stellar model with all 11 supplied quadrupole radial orders. Each star has mass `0.15 Msun` and radius `0.18512622710448365 Rsun`. All runs have the same incoming velocity `7.862967224748544 km/s`, which preserves the exact baseline value underlying the rounded `7.862967 km/s` request. The initial and outgoing separations are both `60 Rstar`. Modes and their velocities initially vanish.

The baseline row is read from the finalized `results/capture.json`. The other two rows are new integrations with DOP853, `rtol=1e-10`, `atol=2e-13`, maximum step `0.12 tdyn`, and 3,601 stored times. The actual pericenter comes from the radial-velocity event rather than a minimum over stored samples. Here `Estar = G Mstar^2 / Rstar`, and the incoming orbital energy is `1.0000000000000154e-4 Estar` in every case.

| Nominal pericenter / Rstar | Actual pericenter / Rstar | Outgoing orbital energy / Estar | Outgoing mode energy per star / Estar | Outcome at 60 Rstar |
|---|---|---|---|---|
| 3.0 | 2.996002174 | −5.328688445e−4 | 3.163970797e−4 | First-pass bound |
| 3.5 | 3.497855030 | +3.928280672e−5 | 3.034707725e−5 | Outgoing unbound |
| 4.0 | 3.998765215 | +9.535882123e−5 | 2.323576905e−6 | Outgoing unbound |

The global energy unit in the next table is `G Msun^2 / Rsun`. The energy uncertainty margin used for classification is the absolute outgoing interaction energy plus ten times the maximum sampled total-energy error. The sign of the outgoing orbital energy exceeds this margin in each case.

| Nominal pericenter / Rstar | Outgoing orbital energy | Outgoing interaction energy | Classification margin | Maximum absolute total-energy error | Relative angular-momentum error |
|---|---|---|---|---|---|
| 3.0 | −6.476418382e−5 | +9.077137783e−9 | 9.077140920e−9 | 3.136732410e−16 | 6.890679926e−15 |
| 3.5 | +4.774381053e−6 | +2.800104641e−9 | 2.800104992e−9 | 3.502142424e−17 | 7.121157814e−15 |
| 4.0 | +1.158978666e−5 | −7.261986620e−10 | 7.261991262e−10 | 4.642756990e−17 | 4.024394476e−15 |

The maximum angularly bounded surface displacement over stored times decreases from `0.09148 Rstar` to `0.04933 Rstar` and `0.02944 Rstar`. The corresponding minimum separation of the enclosing surface spheres over stored times is `0.83858 Rstar`, `1.40514 Rstar`, and `1.94103 Rstar`. Every run terminates on the outgoing-radius event without spherical contact. The surface bounds apply to the reconstructed linear displacement and do not establish the accuracy of omitted nonlinear stellar physics.

These three points check the expected decrease in transfer for increasingly distant encounters within this conservative quadrupole model. They do not determine a precise capture threshold or a capture cross section. The bound outcome describes the first passage only. No damping, later return, or permanent capture has been established by this audit.

`41_pericenter_scan.py` reproduces the two new integrations and reads the baseline. Full numerical values are preserved in `41_pericenter_scan.json` and `41_pericenter_scan.csv`. No solver files were modified.

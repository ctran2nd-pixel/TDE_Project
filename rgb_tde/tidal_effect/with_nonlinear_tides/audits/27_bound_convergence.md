# Agent 27: bound eccentric binary numerical convergence

Result: PASS for the specified two-period comparison. No solver defect was found. This is a short numerical convergence check, not an eight-period or long-term stability proof.

The two stars each use the MAMS0p15Msun model with all 11 available modes, so the coupled problem has 22 modes and 226 first-order coordinates. The initial osculating ellipse has a = 6 Rstar and e = 0.4. The state starts at apocenter with the solver's instantaneous adiabatic displacement and displacement velocity. Both integrations use the identical initial state and run for two initial Kepler periods, with 1601 common output times. One Kepler period is 13.429135069143134 code time units.

| Setting | Baseline | Tight |
|---|---:|---:|
| rtol | 1e-10 | 1e-12 |
| atol | 2e-13 | 2e-15 |
| Maximum step / stellar dynamical time | 0.12 | 0.06 |
| Accepted steps | 1089 | 2177 |
| RHS evaluations | 16337 | 32657 |
| Maximum absolute total-energy error | 6.7654e-17 | 5.2042e-17 |
| Maximum energy error / actual exchange scale | 2.4455e-12 | 1.8812e-12 |
| Maximum relative total-angular-momentum error | 3.4974e-15 | 2.6231e-15 |

The actual exchange scale in this audit is max[peak-to-peak Eorb, peak-to-peak Emodes], evaluated on the common output grid. It is not the initial orbital binding energy. The invariant errors are near floating-point accumulation limits, so these two settings do not establish a formal integrator convergence order.

| Event or observable | Baseline | Tight |
|---|---:|---:|
| First pericenter / Rstar | 3.595258563083421 | 3.5952585630834286 |
| Second pericenter / Rstar | 3.595324090493582 | 3.5953240904935853 |
| Advance between the first two pericenters, degrees | 0.7068559291077693 | 0.7068559291075148 |
| Final orbital energy | -0.010128795451185392 | -0.010128795451185366 |
| Final total mode energy | 6.072062543353788e-7 | 6.072062543335446e-7 |

Pericenters are root-located events, not minima on the sampled time grid. Their largest time difference is 1.8519e-15 of the initial orbital period. The apsidal-advance difference is 2.5446e-13 degrees.

The maximum Cartesian position difference at equal times is 1.7555e-13 Rstar. The maximum velocity difference is 2.9262e-14 of sqrt(Mstar/Rstar). The maximum energy-weighted mode-state difference is 1.0061e-11 of the peak reference mode-state norm. This norm is sqrt(sum[delta p squared + omega squared delta u squared]), normalized by the maximum sqrt(sum[p squared + omega squared u squared]) of the tighter trajectory. The final total mode-energy relative difference is 3.0206e-12.

Equal-time coordinate differences are phase-sensitive. They directly test whether the two integrations agree in orbital and mode phase over these two periods. They should not be interpreted as a secular energy-loss error or extrapolated linearly to an arbitrarily long integration. Event-based pericenter radius and apsidal-angle agreement provides a complementary check that is less sensitive to a mere time shift.

Reproduce with `python ../audits/27_bound_convergence.py` from the package directory. The script writes `27_bound_convergence.json` containing the settings and all reported measurements, and intentionally does not save large trajectories.

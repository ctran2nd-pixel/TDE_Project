# Audit 51: output sampling and pericenter events

The default capture calculation was independently rerun with 301 and 3601 output times. Both runs used all 11 modes in each 0.15-solar-mass star, the same initial state, relative tolerance 1e-10, absolute tolerance 2e-13, and maximum integration step of 0.12 stellar dynamical times. This audit tests output sampling, not integration-tolerance convergence.

Both runs took 2781 accepted steps and 41717 RHS evaluations. The pericenter time, pericenter radius, terminal time, terminal state, and outgoing orbital energy were bitwise identical. Both terminated at the outgoing-radius event after 109296.40355004062 seconds. The final orbital energy was -6.476418381787252e-5 in code energy units. Matching interior output times differed by at most 1.42e-14 code time units due to floating-point construction of the two uniform grids. Their state vectors differed by at most 6.86e-15.

| Quantity | 301 outputs | 3601 outputs |
| --- | ---: | ---: |
| Event pericenter / stellar radius | 2.99600217385701 | 2.99600217385701 |
| Minimum saved separation / stellar radius | 2.99684350713570 | 2.99600541850961 |
| Largest sampled surface displacement / stellar radius | 0.0735765829762 | 0.0763083645825 |
| Largest surface displacement bound over saved times | 0.0906332771884 | 0.0914835216097 |
| Largest saved total-energy error, code units | 3.07276448210e-16 | 3.13673241027e-16 |
| Largest saved fractional angular-momentum error | 5.60869296275e-15 | 6.89067992566e-15 |

The code calls `solve_ivp` with dense output and event functions before constructing the requested output grid. Thus `samples` does not change the integration or event search. The observed invariance is consistent with this design. The minimum separation from the saved grid slightly overestimates the event pericenter. Increasing output resolution can also reveal larger surface displacements and conservation residuals that were missed by a coarser grid.

The finalized bound-binary metadata gives a smallest event radius of 3.595258563083421 stellar radii and a smallest saved radius of 3.595267592227439 stellar radii. The capture values are shown in the table. `make_report.py` correctly takes the minimum of `pericenter_radii_rsun` for its minimum-separation card. Its fallback to the saved minimum is relevant only if there is no pericenter event. The current simulations both contain genuine pericenter events. The overview figures plot the sampled separation as a time series and use event times and angles for apsidal advance.

The surface-displacement bound is an angular upper bound at each evaluated time. A maximum of this bound over saved times is not automatically a uniform bound between saved times. Similarly, `minimum_surface_enclosure_gap_rsun` is a minimum over saved times. These statistics should be described as sampled extrema. The UI's original wording `正值表面包络间隙` would be more precise as `采样时刻最小表面包络间隙`. This wording issue does not affect the capture classification or the event radius.

A perfectly circular solution has identically zero radial velocity, so pericenter events are degenerate and their count or angle is not a meaningful diagnostic. No circular-event count was used for this audit or either delivered example. The circular-initial-state review is handled separately.

Reproduction: `python audits/51_event_sampling_check.py` when this audit directory is packaged beside the solver. The corresponding JSON records the measured values. No solver or visualization files were changed by this audit.

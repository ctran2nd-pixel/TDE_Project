# Agent 40: small incoming-speed scan

Completed an actual four-run scan with the coupled solver. Both stars use the MAMS 0.15 solar-mass model and all 11 supplied quadrupole modes. The nominal point-mass pericenter is 3 stellar radii, with initially unexcited modes at incoming separation 60 stellar radii. Every run terminates at the outgoing crossing of the same separation. Controls are DOP853, rtol = 1e-10, atol = 2e-13, and maximum step = 0.12 stellar dynamical times. Diagnostics use 1,201 uniformly spaced output times and the event root for the actual pericenter.

Energies below use G Mstar^2 / Rstar. A first-passage capture requires outgoing orbital energy below minus the residual interaction-energy magnitude and ten times the maximum sampled total-energy error.

| Incoming speed (km/s) | Initial orbital energy | Outgoing orbital energy | Actual pericenter / Rstar | First-passage outcome |
|---:|---:|---:|---:|---|
| 7.862967 | 1.000000e-4 | -5.328688e-4 | 2.99600217 | captured |
| 15 | 3.639231e-4 | -2.704699e-4 | 2.99600908 | captured |
| 20 | 6.469743e-4 | +1.103166e-5 | 2.99601631 | unbound |
| 25 | 1.010897e-3 | +3.729018e-4 | 2.99602567 | unbound |

The mode energy gained varies modestly from 6.32794e-4 to 6.38059e-4 over this scan. The incoming kinetic-energy increase therefore changes the outgoing orbital-energy sign. This establishes both capture and noncapture outcomes in the implementation, without identifying a precise critical speed. Even the smaller positive outgoing energy at 20 km/s exceeds the residual interaction-energy magnitude by a factor of about 245. Its noncapture classification is numerically separated from zero under the stated test.

All four runs reach the outgoing event. There is no contact event. The minimum sampled conservative surface-enclosure gap is greater than 0.838 stellar radii in every run. Maximum sampled total-energy errors are between 1.99e-15 and 2.58e-15 stellar energy units. Relative angular-momentum errors are between 6.24e-15 and 1.07e-14.

The results concern the Newtonian conservative linear quadrupole model and the first passage. They do not establish permanent capture, a converged physical critical speed, nonlinear stellar survival, or a subsequent return. Finite initial separation, neglected nonlinear response, higher multipoles, and dissipation remain model limitations.

Reproduction: run `python ../audits/40_capture_speed_scan.py` from the PerTDE-binary directory. The script writes the exact values and controls to `40_capture_speed_scan.json` and `40_capture_speed_scan.csv`. It writes no large trajectory archive.

Verdict: PASS. No solver correction was required for this scan.

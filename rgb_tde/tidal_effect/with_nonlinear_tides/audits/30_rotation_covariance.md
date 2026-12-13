# Audit 30: Full-trajectory rotational covariance

**Result: passed.** The coupled orbit and stellar-mode trajectories transform covariantly under a generic three-dimensional proper rotation. No solver change was required.

The independent run uses unequal 0.15 and 0.3 solar-mass stellar models with one f mode per star. The initial osculating ellipse has eccentricity 0.35 and semimajor axis 4.5 times the sum of the stellar radii. Independently seeded free displacements and momenta populate all five STF components, including xz and yz, in both stars. This exercises three-dimensional mode torques rather than only rotating a planar, reflection-symmetric solution.

Both initial vectors are transformed by a Rodrigues rotation with angle 0.731 radians around the normalized axis (0.39, -0.72, 0.57). The STF mode variables are reconstructed as Cartesian tensors, transformed as O u O^T and O p O^T, and projected back onto the orthonormal basis. Original and rotated initial data are separately integrated for 1.1 initial Kepler periods with DOP853. Tolerances are rtol = 2e-12 and atol = 2e-15. The step cap is 0.07 times the shortest mode period. Comparison uses 1,201 common physical times.

Relative errors below are the maximum absolute component difference over all samples divided by the maximum absolute component magnitude of the expected transformed quantity. The pass threshold was 2e-8 for every comparison.

| Quantity | Maximum relative difference |
| --- | ---: |
| Relative position | 2.45e-14 |
| Relative velocity | 1.27e-14 |
| Canonical displacement u | 4.04e-11 |
| Canonical momentum p | 2.34e-10 |
| Total energy | 7.88e-15 |
| Orbital energy | 7.88e-15 |
| Stellar mode energies | 5.04e-11 |
| Interaction energy | 1.86e-11 |
| Total angular momentum vector | 3.72e-15 |
| Orbital angular momentum vector | 3.54e-15 |
| Mode angular momentum vector | 6.93e-11 |
| Individual stellar quadrupole tensors | 2.65e-11 |
| Spectral surface-displacement upper bounds | 6.36e-11 |
| Surface-enclosure gap | 4.12e-14 |

The total-energy drifts are 6.77e-17 and 2.78e-17 in code energy units for the original and rotated integrations. The minimum separation is 2.925 times spherical contact separation, so neither trajectory is contact-terminated. The coordinate-dependent adaptive solver can choose slightly different internal steps, which accounts for finite numerical discrepancies.

The fixed 14-direction sampled surface maximum is intentionally excluded from a rotation-invariance assertion. A fixed sampling grid changes which physical surface directions are probed when the star is rotated. The spectral upper bound and enclosure gap are rotation invariant and were tested directly.

Reproduction: run `python audits/30_rotation_covariance.py` from the packaged project root, or run the script by its absolute path from any working directory. The script writes `30_rotation_covariance.json` beside itself and fails with an assertion if any comparison exceeds the threshold.

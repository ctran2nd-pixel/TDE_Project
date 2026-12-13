# Reviewer 22/64: Solar-mass multimode binary

**Verdict: PASS for this one-orbit conservative, weak-tide test.** No solver edits were made. The bundled `MAMS1Msun.npz` model supports stable simultaneous evolution of all 33 quadrupole mode families per star, including 20 g modes, 1 f mode, and 12 p modes. This exercises 666 real state variables and a different stellar structure from the fully convective low-mass example.

## Setup and reproducibility

```python
import numpy as np
from binary_tides import Star, BinaryTideCalculator
star = Star.load("MAMS1Msun", modes="all")
calc = BinaryTideCalculator(star, star)
a = 10*star.radius
T = 2*np.pi*np.sqrt(a**3/calc.total_mass)
y0 = calc.eccentric_initial_state(a, 0.2, mode_initialization="adiabatic")
sim = calc.run(y0, T, samples=1001, rtol=1e-10, atol=1e-12)
```

The model has mass 1 solar mass and radius 1.0357883728023871 solar radii, mode frequencies 0.5701944726731529 to 18.374678511860143 in the solver units, and mode-sum k2 = 0.013087052991313538. The initial semimajor axis is 10.357883728023872 solar radii and eccentricity is 0.2. The initial point-mass period is 2.730453993964256 days. This adiabatically initialized orbit starts at apocenter and is evolved for that one period. It is not an exact periodic solution of the coupled tide-orbit system.

## Numerical checks

| Quantity | Result |
|---|---:|
| Finite state and diagnostics | All finite |
| Integration termination | Requested time limit |
| Accepted steps / RHS evaluations | 490 / 8120 |
| Integration time | 0.435 s |
| Sampled separation / stellar radius | 7.9999707462 to 12.0000000000 |
| max absolute total-energy error | 1.1796119637e-16 |
| max total-energy error / initial orbital-energy magnitude | 2.4436567128e-15 |
| Orbital-energy peak-to-peak exchange | 8.7584196333e-08 |
| max total-energy error / orbital-energy exchange | 1.3468319777e-09 |
| Relative total-angular-momentum error | 9.9582744424e-16 |
| max orbital z and vz | Exactly 0 in sampled output |
| max out-of-plane STF components and momenta (xz, yz) | Exactly 0 in sampled output |
| max RMS displacement / radius, each star | 1.6027066592e-04 |
| max sampled surface displacement / radius, each star | 2.0505847008e-03 |
| max mode energy / stellar binding energy, each star | 2.9452773179e-08 |

All energies are in G M_sun^2 / R_sun. The sampled mode angular momentum reaches 1.0830189678e-08 in the solver angular-momentum unit. The orbital and mode sectors exchange energy and angular momentum while their total remains conserved to the reported numerical precision. The planar subspace is preserved exactly by the computed trajectory.

The peak energies, summed over both stars, in the g/f/p families are respectively 7.6397214646e-08, 9.8007027111e-09, and 1.1383231625e-08. The g-mode family is materially populated in this test. These are instantaneous oscillator energies including the finite-separation equilibrium response; their values do not by themselves measure irreversible deposition or establish resonance.

## Scope

This demonstrates correct execution and conservation with the full solar-mass mode set for a weak, eccentric binary. The mode-sum response differs substantially from an f-mode-only test. It does not validate long-time resonant evolution, nonlinear deformation, or the completeness of the supplied GYRE mode set. The surface-displacement check uses the diagnostic angular samples and is not an exact maximum over the sphere.

Machine-readable measurements are in `22_solar_multimode_results.json`.

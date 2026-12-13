# Audit 37: mode spectrum, encounter timescales, and energy partition

**Result: pass for the implemented dynamical-tide interpretation.** The two examples use the same nonrotating 0.15 solar-mass stellar model. Its fundamental quadrupolar mode dominates the retained energy, but the pericenter forcing is fast enough that an instantaneous equilibrium response is not quantitatively interchangeable with the dynamical calculation. Neither example requires an instantaneous mode resonance to excite the f mode.

The calculation is reproduced by `python 37_frequency_timescales.py` from this directory. The JSON contains the input file hashes, all eight bound-orbit pericenter measurements, both stars' mode energies, and interpolation checks. This audit reconstructs energies from the saved canonical coordinates, independently of the stored diagnostic arrays. It performs no new orbit integration and makes no solver changes.

## Measurement

At each solver-detected pericenter time, a cubic Hermite interpolant of the saved Cartesian positions and velocities supplies the orbit state. The orbital angular rate is

\[
\Omega_p=\frac{|\boldsymbol R\times\boldsymbol V|}{R^2},
\qquad \tau_p=\frac{1}{\Omega_p}=\frac{R_p}{V_p}.
\]

The last equality holds at pericenter. Interpolated separation agrees with the solver's event separation to less than 1.5e-9 relative. The saved sampling intervals are 35.65 s for the bound binary and 30.36 s for capture. Frequencies are read from the converted stellar model, using the code time unit 1592.8584656 s.

| Quantity | Bound binary, first pericenter | Capture, only simulated pericenter |
|---|---:|---:|
| Orbital angular rate, inverse code time | 1.1941861 | 1.8757949 |
| Encounter timescale, R_p / V_p | 1333.844 s | 849.165 s |
| Gravitational timescale, sqrt(R_p^3 / M_total) | 1579.115 s | 1201.245 s |
| Quadrupolar pattern period, pi / Omega_p | 4190.396 s | 2667.729 s |
| 2 Omega_p / omega_f | 0.339281 | 0.532934 |
| omega_f times encounter timescale | 5.894815 | 3.752812 |
| 2 Omega_p / omega_p1 | 0.153033 | 0.240380 |

Across the eight binary pericenters, `2 Omega_p / omega_f` decreases slightly from 0.339281 to 0.338999. The encounter timescale increases from 1333.844 to 1334.955 s. These changes come from the evolved orbit and its tidal exchange, not from a prescribed repeating Kepler orbit.

## Actual retained spectrum and energy

Each star has one f mode and ten p modes in this example. All five real STF components are included for every listed radial mode. The canonical modal energy is reconstructed as

\[
E_n(t)=\frac12\sum_{a=1}^{5}
\left[p_{na}(t)^2+\omega_n^2u_{na}(t)^2\right].
\]

Summing these energies reproduces the stored energy of each star to an absolute difference below 2.8e-20 in code energy units. Both stars have identical energies by symmetry. The table gives **per-star** energies in units of G M_sun^2 / R_sun. Peaks mean maxima on the saved time samples, not independently optimized continuous-time extrema.

| n_pg | Frequency, mHz | Period, s | Capture final mode energy | Binary sampled peak mode energy |
|---:|---:|---:|---:|---:|
| 0 | 0.703372 | 1421.723 | 3.84544559e-5 | 2.44314035e-5 |
| 1 | 1.559410 | 641.268 | 3.21552027e-11 | 2.48906855e-8 |
| 2 | 2.376483 | 420.790 | 6.96075226e-17 | 3.59693360e-10 |
| 3 | 3.173962 | 315.064 | 3.77252871e-19 | 4.55849697e-12 |
| 4 | 3.947748 | 253.309 | 5.09701900e-21 | 5.03725110e-14 |
| 5 | 4.700910 | 212.725 | 3.66680021e-22 | 4.10321385e-15 |
| 6 | 5.429888 | 184.166 | 1.65112756e-20 | 1.62763895e-13 |
| 7 | 6.145826 | 162.712 | 7.02762939e-21 | 7.48802713e-14 |
| 8 | 6.865906 | 145.647 | 1.50828608e-22 | 1.51951956e-15 |
| 9 | 7.578471 | 131.953 | 2.35251708e-21 | 2.57362673e-14 |
| 10 | 8.276273 | 120.827 | 2.31100461e-22 | 2.48856724e-15 |

For capture, all p modes together contain 8.3619e-7 of the final stellar mode energy. The final f-mode fraction is therefore 0.9999991638. For the bound binary at the saved final time, the combined p fraction is 5.5237e-5. The ratio `max_t E_p(t) / max_t E_all(t)` is 0.00103267 for the binary and 0.00102412 for capture. The numerator and denominator can attain their maxima at different times. The peak table therefore cannot be summed to obtain the exact peak total energy.

This dominance is a property of the chosen stellar model and encounters. It does not show that f-only truncation is suitable for every available PerTDE model. In particular, this low-mass model has no retained g modes, so it cannot test g-mode excitation in a stratified star.

## Dynamical interpretation

In a planar orbit, the quadrupolar tidal tensor contains an azimuthally invariant component and components proportional to `R(t)^(-3) exp(plus or minus 2 i phi(t))`. A circular orbit with constant separation has a static term and a monochromatic forcing term at twice the orbital angular frequency. An eccentric orbit modulates both the amplitude and phase. Even for a fixed Kepler ellipse its forcing has multiple harmonics of the mean motion. The actual backreacting binary also precesses. A flyby produces a pulse with a continuous Fourier spectrum.

The mode amplitude remaining after a localized forcing pulse depends on the forcing's Fourier component at the mode frequency. It is not determined solely by whether the instantaneous value `2 Omega(t)` crosses `omega_n`. Thus the measured capture f-mode ringing and transfer of orbital energy are consistent with `2 Omega_p / omega_f = 0.533`. No claim of a resonance crossing is needed or established by this audit.

For a constant-amplitude monochromatic forcing at frequency sigma, the undamped forced-oscillator response relative to the static response is

\[
\frac{u(\sigma)}{u(0)}=
\frac{1}{1-(\sigma/\omega_n)^2}.
\]

Substitution of `sigma = 2 Omega_p` gives illustrative f-mode factors 1.130 for the bound binary and 1.397 for capture. These factors are **timescale diagnostics**, not measured correction factors for the nonstationary trajectories. The finite envelope derivative and the free oscillations require the full time-dependent solution. The lowest p mode is further from this dynamical scale, and higher p modes have still smaller forcing-to-mode-frequency ratios.

A conservative, instantaneous equilibrium-tide model has no independently evolving stellar oscillator capable of retaining the observed post-encounter energy. Its deformation disappears with the tidal field at infinite separation. The positive final stellar mode energy in this run is therefore precisely the physical channel that the dynamical degrees of freedom add to the capture calculation. No damping or irreversible thermalization is assumed. The present spectrum audit supports first-passage energy capture and does not establish permanent capture after subsequent passages.

# Audit 28: analytic point-mass controls

Scope: independently inspect `run_examples.py`, the four saved main/control trajectories, their metadata, and the control time handling in `make_figures.py`. Recompute conic invariants directly from saved positions and velocities without using solver diagnostic routines. Reproducible calculations are in `28_pointmass_controls.py`, with machine-readable results in `28_pointmass_controls.json`.

Outcome: **pass**. No code change is required for the controls.

## Control identity and fair comparison

Both controls have exactly six state coordinates, empty mode lists, identically zero quadrupole moments, zero mode energies, and zero interaction energy. The initial relative position and velocity match the respective coupled simulation exactly. The bound runs start with the same osculating ellipse. The capture runs start with the same incoming osculating hyperbola at the same finite radius.

The bound coupled run additionally initializes its modes with the instantaneous adiabatic displacement and its derivative. Its initial full Hamiltonian therefore differs from the control's Hamiltonian. This is expected for a comparison holding the orbital initial conditions fixed. It must not be described as a comparison at equal total energy.

## Bound control

For relative position R, relative velocity V, total mass M, and reduced mass mu, the independent audit uses E = mu |V|²/2 − M1 M2/R, h = R × V, and e = (V × h)/M − R/R. It reconstructs the analytic ellipse by solving Kepler's equation from the initial apocenter.

| Quantity | Result |
|---|---:|
| Initial eccentricity | 0.4 |
| Analytic period | 21,390.711481063 s |
| Analytic pericenter | 0.666454417576141 Rsun |
| Largest event pericenter error | 4.44 × 10⁻¹⁵ Rsun |
| Largest event time error | 1.06 × 10⁻⁹ s |
| Largest trajectory error over eight periods | 5.62 × 10⁻¹³ Rsun |
| Final position error after eight periods | 2.54 × 10⁻¹³ Rsun |
| Largest energy drift | 1.14 × 10⁻¹⁶ in code units |
| Largest relative angular momentum drift | 4.20 × 10⁻¹⁵ |
| Total apparent apsidal angle span | 8.53 × 10⁻¹³ deg |

The orbital energy remains negative for the complete run. The conic radial residual remains below 2.00 × 10⁻¹⁴ Rsun. The observed apsidal advance of the coupled run is therefore absent in the Newtonian control.

## Hyperbolic control

The hyperbola has e = 1.0006000000000002 and E = +1.2153869471612753 × 10⁻⁵ initially. Every saved energy remains positive and every saved eccentricity remains above unity. The final energy is +1.2153869471648315 × 10⁻⁵. It does not capture.

Its analytic pericenter is 0.555378681313451 Rsun and the event radius differs by 2.33 × 10⁻¹⁵ Rsun. Using the hyperbolic eccentric anomaly, the predicted flight time from the incoming starting radius to the same outgoing radius is 108,616.963652169 s. The saved control duration is 108,616.963652164 s, a difference of 5.22 × 10⁻⁹ s. The final radial velocity is positive, and the initial and final radii agree exactly at the saved precision.

The largest energy drift is 5.46 × 10⁻¹⁷ in code units. The largest relative angular momentum drift is 5.96 × 10⁻¹⁵. The conic radial residual remains below 1.12 × 10⁻¹³ Rsun.

## Time axes

The bound runs share the same duration but have different sample counts. The capture runs independently stop at their outgoing-radius events. Their durations differ by 679.439897877 s. `make_figures.py` evaluates the control curves using the control's own `t` array. It uses the same initial epoch for both runs and shifts both capture time axes by the coupled run's pericenter time. That is a physically consistent comparison. The plotted runs must not be paired by sample index.

No missing backreaction, false capture, initial-orbit mismatch, or control-time mismatch was found within this audit's scope.

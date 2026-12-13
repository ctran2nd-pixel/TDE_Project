# Review 64: final scientific claim audit

The two requested demonstrations are supported by the supplied calculations. Both stellar quadrupoles evolve together with their common orbit. The bound case completes eight initial Kepler periods. The encounter changes a positive incoming orbital energy into a negative outgoing orbital energy while a matching point-mass control remains unbound. No remaining material scientific blocker was found for presenting these as demonstrations of the stated conservative linear quadrupole model.

This is one focused final review. The requested collection consists of 64 focused agent tasks, including analytic checks, numerical comparisons, implementation work, and artifact reviews. It must not be described as 64 independent full solver implementations or 64 separate end-to-end validations.

## Independent calculation

`64_recompute_claims.py` reads the raw `y` and `t` arrays and the stellar NPZ. It does not import the solver, call its diagnostics, or use run metadata to obtain masses, frequencies, couplings, energies, or time scales. It reconstructs the five STF basis matrices, full mode tensors, per-star quadrupoles, monopolar tidal Hessian, oscillator energies, interaction energy, and angular momentum. Saved diagnostic arrays are used only for a final agreement comparison.

The independently reconstructed Hamiltonian is

\[
H=\frac{\mu V^2}{2}-\frac{M_1M_2}{R}
+\frac12\sum_n(p_n:p_n+\omega_n^2u_n:u_n)
+\frac12\sum_AQ_A:E_A.
\]

Mode angular momentum is reconstructed as the sum of the three column-vector cross products of each STF tensor pair, with coefficient two. This gives the same conserved vector without copying the solver's array contraction. Total energies agree with saved diagnostics to at most approximately \(2\times10^{-18}\) in the bound run and \(9\times10^{-20}\) in the capture run. Recomputed total angular momenta agree at the displayed floating-point precision.

## Bound binary

From the raw initial position and velocity, the independently inferred semimajor axis is exactly \(6R_\star\). The saved duration is exactly eight of its initial Kepler periods, or 47.5349144 hours. The largest sampled orbital energy is still negative, \(-0.0101148387046\) in solar code units.

A cubic Hermite interpolation constructed from saved positions and velocities identifies eight negative-to-positive radial turning points. The first has \(R_p=3.59525856R_\star\). The independently reconstructed mean apsidal advance is \(0.7198452^\circ\), consistent with the solver's more accurately located event value of \(0.7198503^\circ\). This interpolation check establishes the event count and advertised approximately \(0.720^\circ\) advance without trusting the event metadata.

The largest independently reconstructed total-energy drift is \(9.71445\times10^{-17}\), or \(1.99021\times10^{-12}\) of the actual exchange scale. The relative total-angular-momentum drift is \(3.67230\times10^{-15}\). These are maxima over saved samples, not certified bounds between output times. They establish numerical conservation of the retained equations and do not measure omitted physics.

## First-pass tidal capture

The saved encounter begins at \(60R_\star\) with negative radial velocity and ends at the same separation with positive radial velocity. One independently located pericenter occurs at \(2.99600217R_\star\). The actual duration is 30.3601121 hours.

| Recomputed quantity | Solar code units |
|---|---:|
| Initial orbital energy | \(+1.2153869471612753\times10^{-5}\) |
| Final orbital energy | \(-6.476418381787252\times10^{-5}\) |
| Final summed mode energy | \(7.690897615155617\times10^{-5}\) |
| Final interaction energy | \(9.077137783306172\times10^{-9}\) |
| Phase-independent endpoint interaction bound | \(1.531166599049897\times10^{-8}\) |
| Endpoint upper orbital energy including that bound and ten drift margins | \(-6.473979501096158\times10^{-5}\) |
| Point-mass control final orbital energy | \(+1.2153869471648315\times10^{-5}\) |

Using \(E_\star=GM_\star^2/R_\star\), the incoming and outgoing orbital energies are \(+1.00000\times10^{-4}E_\star\) and \(-5.32868845\times10^{-4}E_\star\). The final mode energy is \(2.91724276\times10^{37}\) J. These reproduce the README claims directly from saved state vectors and model data.

The endpoint remains bound under the stated fixed-energy phase bound. Its binding energy is about 4230 times that interaction bound. This phase test concerns the specified outgoing separation and fixed per-star oscillator energies. It is not a bound on subsequent physical exchange between modes and orbit.

The largest independently reconstructed energy drift is \(3.13714\times10^{-16}\), approximately \(1.83008\times10^{-12}\) of the exchange scale. The relative total-angular-momentum drift is \(6.89068\times10^{-15}\). Tiny differences from metadata drift values come from tensor reconstruction and floating-point summation order.

The tolerance comparison in review 17 independently varies tolerances and maximum step, and all three results have negative outgoing energy. The loosest-to-tightest outgoing-energy change is approximately \(5.38\times10^{-10}\) of the binding margin. Review 15's common-outgoing-radius comparison changes incoming separation from 60 to 120 stellar radii and measures 0.0115 percent sensitivity in the binding energy. Review 16 finds that adding all supplied p modes to the f mode changes binding by approximately \(5.81\times10^{-5}\) fractionally. These comparisons address distinct uncertainties. None tests omitted angular multipoles or nonlinear fluid effects.

## Coupling and physical interpretation

The source's mode force is \(-c_nE_A/2\), and its orbital acceleration differentiates the same \(Q_A:E_A/2\) term at fixed mode coordinates. The companion mass appears separately for each star. The five angular components of every retained radial order are present. The two monopole-quadrupole interactions are distinct, and no extra quadrupole-quadrupole interaction is implicitly inserted or double counted. The equations in `THEORY.md` match those operations.

`README.md` and `THEORY.md` clearly state the relevant limits:

- Stellar backgrounds are fixed, spherical, and nonrotating. Modes are linear, adiabatic, undamped, and restricted to angular degree two.
- Mode angular momentum is evolved, but no independently evolving background spin or heat reservoir is included.
- Higher multipoles, quadrupole-quadrupole coupling, nonlinear fluid motion, mass transfer, disruption, relativity, and gravitational radiation are absent.
- Zero incoming modes are imposed at finite separation. The preparation dependence is measured rather than silently treated as an exact state arriving from infinity.
- Contact stopping uses undeformed radii. The positive sampled enclosure-gap diagnostic supports separation of the two reconstructed linear surfaces at sampled times, but is not a continuous collision test.
- The maximum surface-displacement bound is approximately 0.092 stellar radii, and the independently audited interior sampled principal strain reaches approximately 0.19 in outer layers. The latter is a material physical limitation. Numerical conservation cannot establish the accuracy of linear fluid theory at this amplitude.
- The capture claim is explicitly first-pass binding. No later apocenter or return is simulated. The approximately 484 day inferred period is not presented as an evolved trajectory. Permanent capture and circularization are not established.

Both main PNG figures were reviewed alongside their data and plotting source. Their labels and qualifications distinguish the actual simulated interval, physical deformation amplitude, point-mass comparison, and first-pass capture. They show no invented return orbit.

The strongest justified deliverable is a working, reproducible conservative binary tide prototype with a resolved bound-binary example and a resolved first-pass capture example. Its numerical precision is much stronger than its established physical approximation accuracy. That distinction is now stated in the user-facing documentation.

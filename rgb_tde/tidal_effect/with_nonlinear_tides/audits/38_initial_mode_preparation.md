# Audit 38: dependence on initial stellar preparation

Status: PASS, with an interpretation requirement. Instantaneous adiabatic preparation is a useful reproducible initial condition, but it is not an exact elimination of free stellar oscillations on an eccentric orbit. Changing preparation changes the physical initial state and the conserved energy and angular momentum.

The reproducible calculation is `38_initial_mode_preparation.py`. Its complete numerical summary is `38_initial_mode_preparation.json`. Both simulations use two equal MAMS 0.15 solar-mass models, all 11 supplied quadrupole modes per star, initial osculating semimajor axis `a = 6 Rstar`, eccentricity 0.4, and two initial Kepler periods. The initial relative position and velocity agree exactly. Both use DOP853 with `rtol = 1e-10`, `atol = 2e-13`, and `max_step = 0.12 tdyn`. The initial period is 21390.7114811 s.

The zero preparation uses `u = p = 0`. The instantaneous adiabatic preparation uses

\[
u_n=-\frac{c_n\mathcal E_n}{2\omega_n^2},\qquad
p_n=-\frac{c_n\dot{\mathcal E}_n}{2\omega_n^2}.
\]

Here each expression is understood componentwise in the fixed orthonormal STF basis. At apocenter the separation derivative vanishes, but the field orientation still changes, so the adiabatic preparation has nonzero mode momentum.

All energies in the table are in the solver unit `G Msun^2/Rsun`. Mode energies are summed over both stars.

| Quantity | Zero preparation | Adiabatic preparation |
|---|---:|---:|
| Initial orbital energy | -0.01012822455967714 | -0.01012822455967714 |
| Initial mode energy | 0 | 1.01506407075004e-7 |
| Initial interaction energy | 0 | -2.02427566406024e-7 |
| Initial total energy | -0.01012822455967714 | -0.01012832548083647 |
| Initial total angular momentum, z | 0.03967995163207274 | 0.03967995430707622 |
| Peak mode energy during two periods | 2.91245390170981e-5 | 2.77530978087679e-5 |
| Mode energy at the common final time | 4.40834587052285e-7 | 6.07206254335379e-7 |
| First pericenter / Rstar | 3.59528833877618 | 3.59525856308342 |
| Second pericenter / Rstar | 3.59534175768338 | 3.59532409049358 |
| First pericenter time / initial period | 0.500264985236826 | 0.500262192820504 |
| Second pericenter time / initial period | 1.500777854548714 | 1.500766074353511 |
| Maximum absolute total-energy drift | 6.07153e-17 | 7.28584e-17 |
| Maximum relative angular-momentum drift | 1.39897e-15 | 3.67230e-15 |

Adiabatic initialization shifts the initial total energy by -1.00921159330511e-7 and initial total angular momentum by +2.67500347567173e-9. Its mode kinetic energy is 2.92623871991646e-10, its elastic mode energy is 1.01213783203012e-7, and its interaction energy is exactly minus twice that elastic energy to the shown precision. These are physical offsets already present at time zero.

The peak total mode energy is 4.71% lower with adiabatic preparation. The largest separation difference at matched times is 1.32751e-4 Rstar. Its first and second pericenters arrive about 0.0597 s and 0.2520 s earlier. The final mode energy differs by 37.7%, which is phase dependent and small in absolute energy. It should not be used as evidence for a corresponding change in dissipation, because no dissipation exists in this model. Both runs remain bound and outside contact. Their conservation errors are many orders of magnitude below their physical differences.

To see why the adiabatic state still permits free ringing, substitute its time-dependent displacement into the oscillator equation. The residual is

\[
\ddot u_{n,\mathrm{ad}}+\omega_n^2u_{n,\mathrm{ad}}
+\frac{c_n\mathcal E_n}{2}
=-\frac{c_n\ddot{\mathcal E}_n}{2\omega_n^2}.
\]

This does not generally vanish. Matching the instantaneous static displacement and its first derivative therefore does not match the exact forced solution and its history. The comparison alone does not measure the free component separately from the forced component.

The implemented `circular_initial_state` addresses a different, exactly periodic preparation. On a self-consistent circular orbit the axisymmetric STF component is constant, while the two rotating components oscillate at `2 Omega`. Their particular-solution amplitudes contain `1/(omega_n^2 - 4 Omega^2)` and their momenta follow the same rotation. The orbital angular frequency must simultaneously include the quadrupole force. This provides an exact circular driven state within the truncated conservative model, below the selected resonance branch. Replacing these denominators by `1/omega_n^2` gives only the slow-forcing limit. The eccentric initial state is not this exact circular solution.

Recommended reporting language: “The eccentric binary starts at apocenter with instantaneous adiabatic displacement and its time derivative. This specified preparation does not eliminate all free ringing.” The comparison supports the orbital result and makes its initial-state dependence explicit. It is not a timestep or solver-convergence check and no solver change is required.

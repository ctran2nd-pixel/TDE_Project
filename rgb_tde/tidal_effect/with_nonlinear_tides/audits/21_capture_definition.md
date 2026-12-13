# Review 21: definition and evidence for first-pass tidal capture

Reviewed `binary_tides.py`, `results/capture_initial.json`, and the full arrays in `results/capture_initial.npz`. No source files changed. Numerical quantities below were independently reconstructed from positions and velocities where applicable. Units are G = M_sun = R_sun = 1 unless stated otherwise.

## Finding

The dataset convincingly demonstrates **first-pass tidal capture within the conservative, linear, monopole–quadrupole model**: an initially positive-energy relative orbit loses enough energy to stellar modes that its outgoing Kepler orbital energy is negative by a large margin. The recorded trajectory stops at its first outbound return to the initial separation. It does not integrate to apocenter or to a second pericenter and does not establish permanent capture or circularization.

## Quantitative definition

Use the actual relative state to compute

E_orb = mu |V|^2/2 - M1 M2/R,

E_int = (Q1:E1 + Q2:E2)/2,

E_total = E_orb + E_modes + E_int.

At the initial and final distant radii, require (i) positive incoming E_orb, (ii) an outgoing radial velocity at the final sample, (iii) negative E_orb at the outgoing sample by more than the residual interaction scale and measured numerical drift, and (iv) a stable negative E_orb over an outgoing large-separation interval. An operational conservative sign-margin check is

E_orb,out + |E_int,out| + delta_E_numeric < 0.

This is a robust finite-radius classification of first-pass binding, not a theorem bounding every later possible transfer of oscillator energy back into the orbit. Because E_int can be accidentally small at a particular mode phase, a useful stricter check replaces |E_int| with the oscillator phase envelope

B_int = sum_A sqrt(lambda_A (E_A:E_A) E_modes,A),

where lambda_A = sum_n c_An^2/(2 omega_An^2) and E_A:E_A = 6 M_B^2/R^6. Cauchy–Schwarz and E_modes,A >= (1/2) sum_n omega_An^2 |u_An|^2 give |E_int| <= B_int at fixed R and mode energy. This envelope is instantaneous; it is not a global bound over subsequent close passages.

Numbers at the outgoing endpoint:

- E_orb,in = +1.2153869471612753e-5.
- E_orb,out = -6.476418381787252e-5.
- E_modes,out = 7.690897615155617e-5 (sum over both stars).
- E_int,out = +9.077137783306172e-9.
- max |E_total(t)-E_total(0)| = 3.186741235478019e-16.
- B_int,out = 1.531166599049897e-8.
- Strict phase-envelope binding margin = 6.474887215156336e-5.
- Binding magnitude / |E_int,out| = 7.135e3.
- Binding magnitude / B_int,out = 4.230e3.
- Binding magnitude / measured total-energy drift = 2.032e11.

For all 532 output samples on the outgoing trajectory with R > 40 R_star, E_orb remains between -6.476467999793137e-5 and -6.476371872452457e-5. Its spread is 9.61273406794444e-10, about 1.48e-5 of the final binding magnitude. The largest |E_int| on that interval is 3.1053309805771024e-8. Thus the binding sign is not a transient interaction-energy sign or a numerical energy-error artifact.

The binding energy at the endpoint is 2.45658e37 J. The final mode energy is 2.91724e37 J; the difference accounts for the initially positive orbital energy and the residual interaction term.

## What was integrated

- Two identical 0.15 M_sun stars, each R_star = 0.1851262271 R_sun.
- Each star carries all 11 modes present in its supplied table: n_pg = 0,...,10.
- Zero initial mode amplitudes and momenta at a finite initial radius R0 = 60 R_star = 11.1075736263 R_sun.
- Incoming point-mass asymptotic velocity inferred from initial orbital energy: 7.862967 km/s.
- Minimum sampled separation: 0.5546933742 R_sun = 2.99629816 R_star. This is a sampled minimum, not an interpolated pericenter event.
- Spherical surface contact is at 0.3702524542 R_sun. It is not reached.
- The closest sampled approach occurs 0.6288127384 days after initialization.
- Total recorded duration: 1.2650046707 days.
- Endpoint: R = R0 on the outbound leg, with radial velocity +0.2226908093 in code velocity units.
- Solver termination is `outbound_radius`.
- There is no damping, gravitational radiation, stellar spin evolution, mass transfer, or nonlinear fluid evolution in this model.

At a finite initial radius, zero modes are a prescribed initial condition rather than the exact state of an initially unperturbed star followed from past infinity. A farther-start check is the appropriate way to establish its negligible impact. The very small residual interaction at the final matching radius makes a large correction implausible, but this reviewer did not replace that convergence check with an assertion.

## Outgoing osculating orbit

From the final state, independently computing h = |R x V|, epsilon = E_orb/mu, a = -M_total/(2 epsilon), and e = |V x (R x V)/M_total - R/R| yields

- a_out = 173.7071223 R_sun = 0.8078192853 AU.
- e_out = 0.9967999202.
- Osculating pericenter = a(1-e) = 0.5558766561 R_sun.
- Predicted apocenter = a(1+e) = 346.8583680 R_sun (about 1.61305 AU).
- Predicted Kepler period = 484.1825408 days.
- Kepler extrapolated time from the last sample to apocenter = 241.4549514 days.

These are outgoing osculating elements and Kepler extrapolations. Apocenter and orbital period were not measured from an integrated completed orbit. Subsequent close passages can change these elements through reversible exchange with the stellar modes, including returning energy to the orbit.

## Recommended wording

“We simulate one initially hyperbolic stellar encounter through its first pericenter and out to 60 stellar radii. Both stars acquire oscillation energy and the outgoing orbital energy becomes negative. The outgoing osculating orbit has a = 0.808 AU and e = 0.99680, establishing first-pass tidal capture in the adopted conservative linear-tide model. Its approximately 484-day return period is a Kepler extrapolation; long-term survival and circularization have not been simulated.”

Avoid “permanently captured,” “stable captured binary,” “circularized,” or wording implying that an apocenter/second passage was evolved.

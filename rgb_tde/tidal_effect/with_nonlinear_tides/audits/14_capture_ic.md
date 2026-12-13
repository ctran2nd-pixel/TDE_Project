# Review 14/64: encounter initial conditions and stopping events

**Verdict:** the hyperbolic/parabolic initial conditions, incoming branch, and directional event handling are correct for the documented model. No source edits were made.

With total mass M, the specific orbital energy is v_inf^2/2. At nominal Kepler pericenter, v_r=0, so h^2=rp^2 v_inf^2+2 M rp, exactly as implemented. At R0, v_t=h/R0 and v_r=-sqrt(v_inf^2+2M/R0-h^2/R0^2). The radicand equals (R0-rp)[v_inf^2(R0+rp)+2M]/R0^2, positive for the accepted inputs. Total orbital energy is mu v_inf^2/2. Initial mode coordinates/momenta vanish, so the initial interaction energy also vanishes.

The code correctly documents rp as the initial point-mass osculating pericenter: tidal backreaction changes the actual closest approach. Invalid negative v_inf, rp at contact, and R0=rp each raised ValueError as expected.

## Executed tests

Both models use equal 0.15 M_sun stars with R*=0.18512622710448365 R_sun. The all-mode model has 11 modes per star, n_pg=0,...,10. Tests used DOP853, rtol=1e-10, atol=1e-12.

| Test | No modes | All 11 modes/star |
|---|---:|---:|
| Initial E_orb, rp=3R*, R0=5rp, v_inf=.01 | 3.750000000000281e-6 | same |
| Outbound event time | 9.9723088483 | 9.9979254609 |
| Final R minus requested outbound R0 | 8.9e-16 | -4.4e-16 |
| Final radial velocity | +0.4158738179 | +0.4134697602 |
| Minimum separation, 4001 output samples | 0.555378681318 | 0.554637403667 |
| Nominal rp | 0.555378681313 | same |
| Final E_orb | +3.74999855e-6 | -7.26269949e-5 |
| Final summed E_modes | 0 | 7.60231917e-5 |
| Maximum absolute total-energy drift | 1.37e-11 | 5.60e-13 |
| Relative angular-momentum drift | 2.14e-10 | 3.68e-12 |

The .01 speed unit is 4.36761969 km/s. This all-mode run is a successful first-passage tidal binding example. Its finite-distance classification should use the interaction term and be described as first-passage capture; a conservative first passage alone does not establish permanent retention after subsequent passages.

The outbound event direction +1 ignores the initial root R=R0 while incoming. It triggers on return after pericenter. A deliberately outgoing initial state at R=R0 correctly terminates at t=0. Parabolic v_inf=0 runs have initial orbital energy 1.73e-18 and complete the outbound event in both mode configurations.

For contact testing, start at R=2(R1+R2), v_r=-.1, zero angular momentum/modes. Both cases terminated at exact spherical contact R=0.3702524542089673: t=.8966226546 without modes, .8952345557 with all modes. Final radial velocities are negative. Thus contact.direction=-1 and terminal=True behave correctly.

## Scope notes

- Zero modes at finite R0 represent initially unexcited stars at that finite distance; convergence with increasing R0 is needed for a quiescent-at-infinity interpretation.
- Contact uses the unperturbed stellar radii. Deformed surfaces can intersect at larger separation; the event is a spherical-background contact cutoff.
- minimum_sampled_separation_rsun is accurately labeled as sampled; use a radial-velocity event or dense-output minimization for a precision pericenter diagnostic.
- Validation is chiefly in initial_state; run accepts an arbitrary correctly shaped y0 without independently checking an initially overlapping configuration. This does not affect the provided constructors or tested cases.

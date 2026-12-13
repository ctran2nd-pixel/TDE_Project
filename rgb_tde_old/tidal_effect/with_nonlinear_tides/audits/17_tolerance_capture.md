# Audit 17: capture tolerance convergence

Independent rerun of the requested equal-star capture case using the current `binary_tides.py`. No solver changes were made.

Both stars use all 11 supplied modes of `MAMS0p15Msun`; each has mass 0.15 M_sun and radius 0.1851262271044836 R_sun. Initial point-mass pericenter is 3 stellar radii; incoming speed is 0.02 sqrt(M_star/R_star); initial and terminal outbound separation are 60 stellar radii. The maximum integration time is 800 stellar dynamical times, with t_dyn = sqrt(R_star^3/M_star) = 0.2056630612261316 code time units (327.5921481 s). Modes start unexcited at the finite initial separation. Diagnostics were evaluated at 5001 uniformly spaced dense-output samples.

Code units are G = M_sun = R_sun = 1. E_out denotes the orbital energy at the outbound-radius event. Energy and angular-momentum drift below are maxima over the sampled trajectory.

| rtol | atol | max step / t_dyn | E_out | max absolute energy drift | max relative angular-momentum drift | abs(E_out - E_out,tight) / capture margin |
|---|---|---|---|---|---|---|
| 1e-08 | 1e-11 | 0.5 | -6.4764183783065296e-05 | 3.4562e-12 | 2.2635e-11 | 5.3806e-10 |
| 1e-10 | 2e-13 | 0.2 | -6.4764183817300498e-05 | 2.1365e-14 | 1.4070e-13 | 9.4485e-12 |
| 1e-12 | 2e-15 | 0.1 | -6.4764183817912421e-05 | 1.2623e-16 | 5.4484e-15 | 0.0000e+00 |

The capture margin from the tightest integration is -E_out = 6.4764183817912421e-05. The initial orbital energy is +1.2153869471612753e-05. The largest energy drift across these runs is 3.4562e-12, or 5.3366e-08 of the capture margin. The largest difference in the outbound orbital energy is 3.4847e-14, or 5.3806e-10 of the margin. All runs terminate at the outbound-radius event after approximately 333.635601982 t_dyn; all three independently give a bound outgoing orbit.

The initial angular momentum is 4.3300870318594351e-02; the final mode angular momentum is 2.1754043894317311e-05. The largest absolute angular-momentum drift is 9.8010e-13, or 4.5054e-08 of the angular momentum transferred to the modes.

At the terminal separation the interaction energy is 9.0771377832728712e-09, with |E_interaction| / capture margin = 1.4016e-04. Thus the residual finite-separation interaction is much larger than numerical tolerance effects, but remains small relative to the capture margin. The final total mode energy is 7.6908976151674171e-05.

These checks support first-passage tidal capture in the conservative linear model. With no damping, long-term survival through subsequent pericenters is a separate dynamical question; the outgoing negative orbital energy established here does not by itself establish permanent capture.

## Run details

| max step / t_dyn | accepted steps | RHS evaluations | final time / t_dyn | runtime / s |
|---|---|---|---|---|
| 0.5 | 1074 | 19484 | 333.635601980574 | 0.831 |
| 0.2 | 1669 | 25037 | 333.635601981502 | 1.029 |
| 0.1 | 3337 | 50057 | 333.635601981518 | 1.892 |

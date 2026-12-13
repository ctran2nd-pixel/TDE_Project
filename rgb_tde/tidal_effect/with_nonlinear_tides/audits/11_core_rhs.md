# Audit 11: RHS, acceleration, quadrupoles

**Result: PASS.** The implementation agrees with the common Hamiltonian for all five real STF components, unequal masses, and nonplanar positions. No source changes made.

Hamiltonian checked independently using full 3×3 tensors:

`H = μ V²/2 − M1 M2/R + 1/2 Σ(p_n² + ω_n² u_n²) + 1/2 Σ_A Q_A:E_A`,
`Q_A = Σ_(n owned by A) c_n u_n`, `E_A = M_B (I − 3 nn)/R³`.

Canonical equations checked: `Rdot=V`, `μ Vdot=−∂H/∂R`, `udot=∂H/∂p`, `pdot=−∂H/∂u`. Orbital canonical momentum is μV.

100 reproducible random states (seed 110064), masses (0.7, 2.3), 3+5 modes, frequencies drawn in [0.3,4], random signed overlaps, generic 3D positions at separation [2.5,8]. Each state used four independent normalized directions per variable group. Central differences used step 1e−5. Both star quadrupoles were separately reconstructed with explicit loops.

Maximum residuals:

- `grad_R_abs`: 8.878814e-12
- `grad_R_scaled`: 1.699844e-10
- `grad_u_abs`: 5.195823e-12
- `grad_u_scaled`: 1.471163e-11
- `grad_p_abs`: 4.902287e-12
- `grad_V_abs`: 1.487099e-11
- `flow_dH_abs`: 1.110223e-11
- `flow_dH_scaled`: 5.438918e-10
- `Q_abs`: 2.775558e-17
- `Q_trace`: 2.428613e-17
- `field_abs`: 8.326673e-17
- STF basis orthonormality: 2.220446e-16

Scaled gradient errors divide by the full analytic gradient norm. The flow derivative residual tests `[H(y+ε f)−H(y−ε f)]/(2ε)` and is subject to finite-difference truncation. Its scaled version divides by |H|.

The monopole force uses total mass in the relative acceleration, the tidal acceleration correctly uses companion-mass weighting and 1/μ, and the mode forcing is −c E/2. The sign convention c≥0 absorbs the original overlap sign into u consistently. These checks exercise instantaneous equations and do not establish long-time integrator accuracy.

# Audit 58: independent regression closeout

Reviewed `tests/test_physics.py` and `tests/test_io.py`, the boundary failures in audit 50, and the circular-initializer failures in audit 52. Added only `tests/test_initialization.py`. The solver changes were made by the root agent before this validation.

## Existing tests assess independent physical consequences

The twelve physics tests are more than restatements of implementation lines. The field test differentiates the Newtonian potential gradient in Cartesian coordinates. The orbital-force test differentiates the Hamiltonian potential. The zero-tide orbit, hyperbolic round-trip time, radial contact time, and uncoupled free-mode motion have independent analytic expectations. The circular evolution test checks a periodic trajectory and twice-orbital mode rotation. The instantaneous conservation check uses a generic unequal-mass state with all five tensor components and requires nonzero orbital exchange, preventing an accidentally decoupled state from passing trivially.

Some tests deliberately reuse the solver's diagnostics or basis. They establish consistency of the orbit, modes, and reported conserved quantities. Such tests alone could miss a common normalization error. The complementary analytic orbit and oscillator checks, eigenfunction-sign test, independent tensor completeness identity, and the separate action and data audits address that limitation. These tests validate the implemented conservative linear quadrupole model. They do not establish the accuracy of that approximation for nonlinear stellar fluid evolution.

The three serialization tests verify exact array round trips, strict JSON behavior before any output file is written, and reconstruction of diagnostics using the bundled stellar models and saved mode order. These are appropriate interface regressions, not theory checks.

## Added regressions target observed failures

Seven new test methods cover:

1. Singleton `D`, `N`, `n_pg`, `xi_r`, and `xi_h` arrays cannot broadcast over a many-mode star.
2. Scalar position, singleton velocity, and scalar velocity are rejected instead of silently broadcasting to three Cartesian components.
3. A zero binding-energy coefficient is rejected before diagnostics can produce nonfinite normalized energies.
4. A zero-overlap mode with frequency below the orbital forcing frequency does not create a fictitious resonance. Both a mixed active/uncoupled spectrum and an entirely uncoupled spectrum are checked.
5. A circular solution with two interior roots and negative residual at both former bracket endpoints selects the lower, Kepler-connected branch.
6. An admissible low root near a coupled pole is not rejected by a fixed frequency margin.
7. A genuinely absent real circular root remains rejected.

The circular cases use synthetic equal-mass stars at unit separation. Their dimensionless circular residual is

\[
F(x)=x^2-1-\epsilon\left(1+\frac{3}{1-\alpha x^2}\right),
\qquad x=\Omega/\Omega_K.
\]

The expected frequency is computed from the smaller root of the analytic quadratic

\[
\alpha z^2-[1+\alpha(1+\epsilon)]z+1+4\epsilon=0,
\qquad z=x^2.
\]

This reference does not invoke the solver residual, the solver derivative, or another numerical root finder. The synthetic overlap follows directly from the quadrupolar action normalization. These cases test the public initializer's mathematics and do not represent additional physical stellar models.

## Executed result

From the project root, `python -m unittest discover -s tests -v` completed successfully after the root agent's fixes. All **22 tests passed in 0.248 seconds**, comprising twelve physics tests, three serialization tests, and seven initialization regression tests. No long demo integrations were needed for this focused closeout.

# Audit 18 — physical regression suite

Implemented `tests/test_physics.py` with Python `unittest` and the packaged stellar data. All 12 tests passed with `python -m unittest discover -s tests -v`. The reported test duration was 0.192 s.

The checks cover the following independent physical constraints.

1. The five real STF tensors are symmetric, trace-free, orthonormal, and complete on symmetric trace-free matrices.
2. The tidal tensor agrees with a finite difference of the gradient of the companion's Newtonian potential.
3. The unequal-mass, nonplanar orbital force agrees with a finite difference of the common Hamiltonian at fixed mode coordinates.
4. Total energy and all three components of total angular momentum have vanishing instantaneous directional derivatives. Orbital energy and angular momentum exchange are separately nonzero in the selected state.
5. With no modes, an eccentric orbit returns to its initial state after the analytic Kepler period.
6. The self-consistent circular solution retains constant separation and has the expected mode rotation at twice the orbital frequency.
7. The circular root search accepts the Kepler endpoint when the tidal frequency correction is below its resolution at wide separation.
8. Hyperbolic initial data reproduce the specified energy and angular momentum. The outgoing radius event occurs at the analytic hyperbolic round-trip time, with positive radial velocity.
9. Reversing the eigenfunction sign and its signed overlap leaves dynamics, quadrupoles, conserved quantities, and surface-displacement diagnostics invariant.
10. A mode with exactly zero overlap remains a regular unforced oscillator with nonzero physical displacement and zero induced quadrupole.
11. The contact event stops radial parabolic infall at the analytic contact time and stellar surface separation.
12. The initial adiabatic mode momentum agrees with a directional derivative of the moving instantaneous equilibrium.

The tests use f-modes of the supplied 0.3 and 0.5 solar-mass models for dynamical checks. They test the conservative monopole–quadrupole truncation implemented in the solver. They do not establish completeness of the finite stellar mode spectrum or validate the approximation after large deformation. Long encounter convergence belongs to the dedicated encounter audits.

No changes to the physics implementation were needed for these tests.

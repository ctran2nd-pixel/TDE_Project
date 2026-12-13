# Audit 25 — Theory document and implementation correspondence

This review created `PerTDE-binary/THEORY.md` from the actual `binary_tides.py` implementation and the derivations in audits 01, 02, 03, 06, 07, 08, and 09. It did not alter the solver or rerun a trajectory.

The document derives the original PerTDE overlap normalization, the real STF displacement convention, the two-star action, the signed transformation to canonical coordinates, both mode and orbital equations, energy exchange, and the mode angular momentum. It states the explicit solar code-unit conversions. It also derives the static limit, the implemented periodic circular preparation, the surface displacement map and all-direction bound, and the finite-radius first-passage capture criterion.

The source comparison confirms the factors `4*pi/15`, `16*pi/15`, and the canonical `c/2` forcing. The tidal Hessian sign, orbital force divided by reduced mass, and positive mode angular momentum agree with the derivations. The code stores orbital velocity while the Hamiltonian uses its conjugate momentum `mu*V`. The document states this distinction explicitly.

The review records three implementation limits that affect interpretation. The circular root finder searches only its specified weak-tide interval below the first retained resonance. Surface contact termination uses undeformed spherical radii. Capture output describes one outgoing passage and inferred Kepler elements, without establishing permanent capture or a simulated return orbit.

During this review, the root agent corrected the misleading exchange-scale energy metric and replaced the looser surface bound with the spectral-spread bound. The theory document uses the corrected surface formula. It avoids presenting total-energy conservation as evidence for omitted nonlinear, higher-multipole, or dissipative physics.

No unresolved algebraic mismatch was identified in the documented dynamics. This is a derivation and source-correspondence audit, not an independent numerical integration, a stability proof, a fluid validation, or an exhaustive code review.

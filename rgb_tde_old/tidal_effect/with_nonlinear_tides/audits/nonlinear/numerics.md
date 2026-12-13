# Nonlinear numerical audit

The nonlinear equations were checked independently against a Cartesian
Hamiltonian, finite differences, symmetry transformations, perturbative
response theory and integrated trajectories. The persisted checks are in
`tests/test_nonlinear.py`.

## Conventions checked

The state retains the original canonical coordinates, with
`U_n = u[n,a] BASIS[a]`, `p = du/dt`, and unit modal inertia. The physical
quadrupole is

\[
Q_A=\sum_n c_n U_n+\sum_{nm}\beta_{nm}\operatorname{STF}(U_nU_m).
\]

The potential used in the reference calculation is

\[
V=-\frac{M_1M_2}{r}
 +\frac12\sum_n\omega_n^2 U_n:U_n
 +\frac16\sum_{A,nmp}\kappa_{nmp}\operatorname{tr}(U_nU_mU_p)
 +\frac12\sum_A E_A:Q_A.
\]

Radial indices in each nonlinear sum belong to one star. The full five
component STF multiplet is retained. The orbital force is differentiated at
fixed `u`, and both nonlinear terms enter the modal force. Canonical
`kappa` differs from a coefficient multiplying physical modal quadrupoles
by the product of the corresponding three linear coefficients `c_n`.

The conserved energy includes the cubic internal potential and the
interaction with the quadratic physical quadrupole. The rotation charge is

\[
\mathbf J=\mu\mathbf R\times\mathbf V
  +2\sum_n\epsilon_{ijk}U_{n,jl}\dot U_{n,kl}.
\]

Its modal contribution uses the original canonical coordinates. Replacing
them with the full physical quadrupole in this expression would be an
incorrect coordinate change.

## Executed checks

The core fixture retains the actual f and first p mode from
`MAMS0p15Msun` and the f mode from `MAMS0p3Msun`. Its nonzero intrinsic
coefficients and manually supplied beta matrix are explicitly synthetic
test inputs. They are not coefficient estimates for those stellar models.

| Check | Independent reference or acceptance condition |
| --- | --- |
| Full potential | Explicit nested Cartesian matrix contractions |
| Orbital and modal forces | Centered differences of the independent potential |
| Modal stiffness | Finite differences of the modal force, plus Hessian symmetry |
| Linear limit | Both kappa and beta zero, agreement within floating-point roundoff |
| Quadratic observable | Explicit sum of STF matrix products |
| Stellar beta matching | Direct angular and radial integration of the material mass quadrupole |
| Eigenfunction normalization | Independent positive and negative rescalings leave canonical beta invariant |
| Rotation covariance | Generic three-dimensional proper rotation of orbit and every multiplet |
| Instantaneous conservation | Directional derivatives of energy and total rotation charge along the RHS |
| Static response | Independently expanded first and second order amplitudes and physical quadrupole |
| Response scaling | Halving forcing gives a factor of approximately four in the nonlinear correction and eight in the cubic remainder |
| Long integration | Two eccentric orbital periods, with nonzero initial coordinates and momenta |
| Integration convergence | Tightening DOP853 tolerances from `1e-6` to `1e-10` reduces energy error by more than a factor of 30 |
| Conservation thresholds | Fine-run energy drift below `3e-9` of `M1*M2/a`, and relative angular-momentum drift below `3e-9` |
| Time reversal | Forward evolution, reversal of all momenta, and backward reconstruction |
| Adiabatic initializer | Nonlinear force residual, positive stiffness and a finite-difference check of the moving-equilibrium velocity |
| Circular initializer | Orbital force balance, tensor rotation equations, one-period trajectory and the entire rotating mode pattern |
| Coefficient archive | Exact array round trip and rejection of a changed stellar mode fingerprint |
| Input validation | Wrong tensor shape, broken permutation symmetry, complex and nonfinite coefficients rejected |
| No retained modes | Exact point-mass RHS and empty modal stiffness |

The initial 15 core tests passed. The two subsequently added initializer
tests passed separately. The complete file contains 17 test methods.
Run it from the project root with

```bash
python -m unittest discover -s tests -p test_nonlinear.py -v
```

The material-quadrupole reference uses seven Gauss-Legendre polar nodes and
16 azimuthal nodes. These integrate the relevant angular polynomials
exactly. Its radial integration uses the supplied stellar grid, so this
checks normalization and angular reduction but does not establish stellar
grid convergence. The separate intrinsic-coupling audits assess the fluid
pressure and self-gravity matching.

## Numerical and physical limits

These tests establish consistency of the retained conservative model.
They do not establish convergence in the number of stellar modes or the
adequacy of a quadrupole-only truncation for a particular encounter.
The production examples must identify whether intrinsic kappa values have
actually been matched to a stellar model.

A cubic potential is a local expansion and is generally unbounded far
from equilibrium. A large-amplitude runaway cannot be interpreted as a
saturation or disruption prediction. Small displacement does not ensure
small displacement gradients, especially for high-order gravity modes.
Conservative mode coupling redistributes energy without producing heat or
guaranteeing permanent tidal capture.

For nearly parabolic encounters, conservation error must be normalized to
a fixed orbital or binding-energy scale, since the total energy can be
arbitrarily close to zero. The long-integration test uses `M1*M2/a` for
this reason.

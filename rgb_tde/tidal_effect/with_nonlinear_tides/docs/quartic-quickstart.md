# Quartic nonlinear tides

The stellar potential now includes both the cubic and quartic material-energy
terms. Their gradients drive the modes, and the same Hamiltonian determines
orbital backreaction, equilibrium initialization and energy diagnostics.
The physical mass quadrupole retains its exact linear-plus-quadratic dependence
on the material displacement.

The supplied quartic coefficient file describes the complete five-component
f-mode multiplet of `MAMS0p15Msun`. The simulation can retain general quartic
tensors for multiple radial multiplets, but the current profile matcher matches
one radial multiplet at a time. The existing eleven-mode archive remains a
cubic comparison model.

## Reproduce the comparisons

Run these commands from the package root with the existing dependencies.

```bash
python -m pip install -r requirements.txt
python -m examples.quartic_comparison --case all --refine
python plot_quartic_comparison.py
python -m unittest discover -s tests -v
```

The example saves linear, cubic and quartic trajectories on identical initial
states and time grids under `results/quartic/`. The cubic and quartic models
share the same cubic coupling and quadratic quadrupole. The bound binary has
two identical stars, semimajor axis `7 R_star`, eccentricity `0.4`, and a duration
of two initial Kepler periods. The encounter starts at `25 R_star`, has nominal
pericenter `4 R_star`, and incoming speed `0.003 sqrt(G M_star/R_star)`.

The `--refine` option reruns each quartic trajectory with a halved maximum step
and tighter integration tolerances. `comparison-f.json` records the observable
differences, numerical convergence, conservation errors and sampled material
strain. Finite strain sampling is recorded as a diagnostic, not a global bound.

The delivered runs give the following comparisons. Quadrupole changes are
norms normalized to the peak reference quadrupole. Energy drift uses the
reference scale recorded with each trajectory.

| Quantity | Bound binary | Encounter |
|---|---:|---:|
| Quartic versus cubic quadrupole change | 0.1088% | 0.1017% |
| Quartic refinement quadrupole change | 4.82e-12 | 9.49e-12 |
| Relative energy drift | 5.00e-15 | 1.70e-12 |
| Relative angular-momentum drift | 3.40e-15 | 1.94e-15 |
| Maximum sampled material strain | 0.0606 | 0.0705 |
| Minimum sampled material Jacobian | 0.9709 | 0.9632 |

All 78 tests pass, including the 58 original checks and 20 quartic checks.
The complete output is in `audits/quartic-test-log.txt`.

The figures show the physical quadrupole and the quartic correction to the cubic
trajectory. `quartic-potential.png` separately illustrates the polynomial along
a tensor direction where the cubic term decreases the potential. Its large
amplitudes extrapolate the polynomial outside the weak-strain domain.

## Load a quartic model

```python
from binary_tides import Star, BinarySystem, NonlinearCouplings

star = Star.load("MAMS0p15Msun", modes="f")
couplings = NonlinearCouplings.load(
    "data/nonlinear/MAMS0p15Msun-f-quartic-fixed-gamma.npz", star
)
print(couplings.boundedness_report())
binary = BinarySystem(star, star, nonlinear=(couplings, couplings))
initial = binary.eccentric_initial_state(7 * star.radius, 0.4)
result = binary.run(initial, t_end=20, max_step=0.02)
result.save("results/my_quartic_binary.npz")
```

Existing nonlinear archives still load. A version-1 archive has no quartic
vertex. The new version-2 archive stores the fourth-order tensor and its
normalization metadata. Every archive is checked against the background,
eigenfunctions, normalization and retained mode ordering.

For a general supplied tensor, use

```python
couplings = NonlinearCouplings.from_star(
    star, kappa, beta, quartic=K4, provenance="Describe the stellar matching"
)
```

Here `K4.shape == (5 * len(star.omega),) * 4`. The indices flatten `u[n,a]`
in C order, with `a` indexing the five orthonormal STF basis tensors.
`K4` is the fourth derivative of the potential and contains no factorial.
Permutation symmetry and rotational invariance are checked on input.
The code evaluates

\[
V_4=\frac1{24}K_{abcd}u_a u_b u_c u_d,
\qquad
\left.\ddot u_a\right|_4=-\frac16K_{abcd}u_bu_cu_d.
\]

The combined indices in this equation refer to the flattened canonical array.
The Hessian is `K4[a,b,c,d] u[c] u[d] / 2`.
Do not replace a multi-radial tensor with an all-`m=0` scalar fit, since mixed
radial quartic interactions have independent angular structures.

## Match coefficients from stellar profiles

The fourth variation of internal energy requires both adiabatic derivatives
`dGamma1/dlnrho` and `d2Gamma1/dlnrho2`, with entropy and composition fixed.
These quantities are absent from the supplied stellar exports. The bundled
example explicitly assumes each material element retains its background
Gamma1 during compression, setting both adiabatic derivatives to zero.
Gamma1 can still vary across the equilibrium star. This is a conditional EOS
completion, not a calibrated nonlinear MESA-EOS prediction.

```bash
python build_quartic_couplings.py --star MAMS0p15Msun \
  --closure fixed-gamma --angular-points 96 \
  --output data/nonlinear/MAMS0p15Msun-f-quartic-fixed-gamma.npz
```

For calibrated thermodynamics, supply both derivatives on `star.r`.

```bash
python build_quartic_couplings.py --star MAMS0p15Msun \
  --dgamma-file dgamma_adiabatic.npy --d2gamma-file d2gamma_adiabatic.npy \
  --angular-points 96 --output data/nonlinear/my_quartic_match.npz
```

The matcher includes full perturbed self-gravity. It integrates the common
orientation of a material-point pair analytically, then performs two radial
integrals and one relative-angle integral. The input eigenfunctions and radial
grid remain independent sources of numerical uncertainty.
`docs/quartic-matching-convergence.json` records the matching checks.

## Boundedness and scope

For the shipped single multiplet, the canonical potential is

\[
V_\star=
\frac{\omega_f^2}{2}u\cdot u
+\frac{\kappa}{6}\operatorname{tr}(U^3)
+\frac{K_{0000}}{24}(u\cdot u)^2,
\qquad U_{ij}=u_a B_{a,ij}.
\]

The matched fourth derivative is `K0000 = 718519.023841771` in code units.
Pressure contributes `749535.773371516` and self-gravity contributes
`-31016.749529745`. Its positive sign makes the retained stellar polynomial
grow without bound for every direction as the amplitude grows, so its minimum
is finite. No positive coefficient has been added by hand.

`boundedness_report()` uses this invariant for a single multiplet. For multiple
multiplets it can establish a sufficient positivity condition from a matrix on
symmetric coordinate pairs or identify a negative quartic direction. If neither
is established it reports `inconclusive`. Positive sampled directions alone
are not a proof. A semidefinite quartic requires analysis of its null directions
and the lower-order terms.

This statement concerns the stellar polynomial. It does not remove the
point-mass collision singularity of the orbital potential. It also does not
justify using a small-displacement expansion at large strain. The model is
a direct restriction to the retained l=2 modes. Omitted l=0 and l=4 daughters
have not been integrated out, so their induced quartic corrections are absent.
Heating, shocks, mass loss and permanent capture are outside this model.

## Implementation and checks

| File | Role |
|---|---|
| `binary_tides/quartic_matching.py` | Pressure and self-gravity fourth variations and matched tensors |
| `binary_tides/nonlinear.py` | Quartic energy, force, Hessian, archive validation and boundedness |
| `binary_tides/system.py` | Common Hamiltonian and orbital backreaction |
| `binary_tides/diagnostics.py` | Separate harmonic, cubic and quartic mode energies |
| `build_quartic_couplings.py` | Profile matching with explicit EOS inputs |
| `examples/quartic_comparison.py` | Paired dynamics and numerical refinement |
| `docs/quartic-theory.md` | Derivation, normalization and limits of the truncation |
| `tests/test_quartic.py` | Dynamics, invariance, boundedness and archive checks |
| `tests/test_quartic_matching.py` | Independent energy and self-gravity benchmarks |
| `audits/quartic.md` | Three-agent implementation and independent audit findings |

The original cubic and linear runs, documents, videos and audit records remain
historical outputs. New quartic results are under `results/quartic/`.

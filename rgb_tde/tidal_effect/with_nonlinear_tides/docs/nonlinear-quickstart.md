# Run the nonlinear upgrade

This page documents the cubic implementation retained for comparison.
Use `quartic-quickstart.md` for the extension through fourth-order stellar
potential energy.

Use Python 3.10 or newer and install the existing requirements. Run commands
from the package root. No new runtime dependencies were added.

```bash
python -m pip install -r requirements.txt
python -m examples.nonlinear_comparison --modes f --case all
python -m examples.nonlinear_comparison --modes all --case binary
python -m unittest discover -s tests -v
```

The comparison uses identical initial states and saves both linear and
nonlinear trajectories in `results/nonlinear/`. The binary uses two
0.15-solar-mass stars, a=7 R_star, e=0.4, and two initial Kepler periods.
The encounter starts at 25 R_star with nominal pericenter 4 R_star. Its
initial speed at infinity is 0.003 sqrt(M_star/R_star). It is a conservative
encounter comparison, not a permanent-capture claim.

## Minimal API

```python
from binary_tides import Star, BinarySystem, NonlinearCouplings

star = Star.load("MAMS0p15Msun", modes="f")
couplings = NonlinearCouplings.load(
    "data/nonlinear/MAMS0p15Msun-f-fixed-gamma.npz", star
)
binary = BinarySystem(star, star, nonlinear=(couplings, couplings))
y0 = binary.eccentric_initial_state(7 * star.radius, 0.4)
result = binary.run(y0, t_end=50, max_step=0.02)
result.save("results/my_nonlinear_binary.npz")
```

`nonlinear=None` retains the original linear solver. `NonlinearCouplings.zeros`
disables both nonlinear vertices for a coefficient-level control. Each file
is bound to the exact background, retained mode orders, eigenfunctions,
normalization and phase convention. A mismatched file is rejected.

The original bound-binary and capture CLI also accepts nonlinear archives:

```bash
python run_examples.py --case binary --modes f --a-rstar 7 --periods 2 \
  --nonlinear-couplings1 data/nonlinear/MAMS0p15Msun-f-fixed-gamma.npz \
  --nonlinear-couplings2 data/nonlinear/MAMS0p15Msun-f-fixed-gamma.npz \
  --output results/my_nonlinear_run
```

The existing strong-encounter defaults were chosen for the linear examples.
Assess strain and numerical convergence when changing the nonlinear orbit.

## Match the coupling constants

Pressure and Gamma1 were recovered from the original MESA format-101 files
for all 25 stellar models. Their source SHA-256 values are recorded under
`data/thermodynamics/`. Density, pressure, radii and masses use the same code
units as the solver, G = M_sun = R_sun = 1.

The cubic pressure term also needs the **adiabatic** derivative
`dGamma1/dlnrho` at fixed entropy and composition. The source exports do not
contain it. A radial derivative through a stratified background is unsuitable.

To use an explicitly assumed material-polytrope EOS completion:

```bash
python build_nonlinear_couplings.py --star MAMS0p15Msun --modes all \
  --closure fixed-gamma \
  --output data/nonlinear/MAMS0p15Msun-all-fixed-gamma.npz
```

In this closure each material element keeps its background Gamma1 while
compressing, so p(rho,X)=p0(X)[rho/rho0(X)]^Gamma1(X). The adiabatic derivative
is zero by assumption even though Gamma1 varies across the star. The supplied
f-mode and 11-mode files use this closure. They demonstrate a consistent
nonlinear completion of the linear data, and are not fully calibrated
nonlinear MESA-EOS predictions.

To use a supplied EOS derivative, save a real `.npy` array on `star.r`:

```bash
python build_nonlinear_couplings.py --star MAMS0p15Msun --modes f \
  --dgamma-file my_adiabatic_eos_derivative.npy \
  --output data/nonlinear/my_matched_couplings.npz
```

`binary_tides.matching.match_couplings` also accepts pressure, Gamma1 and
this derivative directly. Eigenfunctions must resolve the center, radial
structure, and any interfaces. The combined pressure matcher rejects
unresolved repeated-radius interfaces. Individual gravity and deformation
routines support explicitly represented one-sided interfaces. The included
0.15-solar-mass example has a strictly increasing grid.

## Equations and diagnostics

For canonical tensors U_n=u_na B_a, the new potential is

```
V3 = sum kappa[n,m,p] tr(U_n U_m U_p) / 6
Q_phys = sum c[n] U_n + sum beta[n,m] STF(U_n U_m)
V_tide = sum_stars E_companion : Q_phys / 2
```

Here `kappa` is the canonical cubic coefficient, not the coefficient of
three physical modal quadrupoles used in some EFT conventions. See
`nonlinear-theory.md` for the exact normalization map. Both forcing and
orbital backreaction differentiate this one potential. `E_modes` includes
the cubic potential. Additional arrays `E_modes_harmonic` and `E_modes_cubic`
make the contributions explicit. Angular momentum uses canonical modes.

For strain checks, call `binary_tides.validity.deformation_metrics(star,u)`.
It returns sampled largest singular norm of grad(xi) and minimum
det(I+grad(xi)). These are finite sampling estimates, not global bounds.
The supplied comparison reports them with the conservation errors.

This is the leading weak nonlinear l=2 mode truncation at interstellar
monopole--quadrupole order. Cubic internal coupling and quadratic tidal
driving are included. The full l=0,4 daughter displacement, quartic
couplings, saturation, heating and mass loss are outside the model. A
cubic potential need not remain bounded at large amplitudes. Continue using
it only where the material strain is small and the truncation is controlled.

## Where to read the code

| File | Role |
|---|---|
| `binary_tides/nonlinear.py` | Canonical coefficients, source term and potential derivatives |
| `binary_tides/nonlinear_pressure.py` | Pressure coupling from the EOS and eigenfunctions |
| `binary_tides/nonlinear_gravity.py` | Cubic self-gravity from radial multipole integrals |
| `binary_tides/matching.py` | Common normalization, thermodynamic inputs and explicit closure |
| `binary_tides/system.py` | Coupled mode and orbital evolution |
| `binary_tides/initial_conditions.py` | Nonlinear adiabatic and rotating circular states |
| `binary_tides/diagnostics.py` | Full physical quadrupole and conserved energy |
| `binary_tides/validity.py` | Sampled material strain and Jacobian |
| `audits/nonlinear/` | Five independent theory/code reviews |

Historical linear results, videos and the earlier 64-task audit are preserved.
They are not nonlinear reruns. The density renderer still uses its documented
first-order density reconstruction.

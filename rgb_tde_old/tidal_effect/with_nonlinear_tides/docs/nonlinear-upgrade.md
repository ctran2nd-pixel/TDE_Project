# Nonlinear upgrade and validation

The existing structured binary-star package was extended and reviewed by
five independent agents. The original 24 tests and 34 new nonlinear tests
pass together: **58 tests passed**. The full log is
`nonlinear-test-log.txt`; machine-readable results are in
`nonlinear-validation.json`.

## Implemented physics

- Cubic stellar potential matched separately from pressure and self-gravity.
- Quadratic physical mass quadrupole matched directly from eigenfunctions.
- The associated nonlinear tidal source force and orbital backreaction.
- Full conserved energy and canonical angular momentum diagnostics.
- Nonlinear adiabatic equilibrium, its time derivative, and rotating circular
  initial states.
- Fingerprinted coefficient archives, explicit EOS input, and sampled material
  strain/Jacobian diagnostics.

`nonlinear=None` retains the previous linear equations and output conventions.
Complete five-component quadrupole multiplets preserve rotational invariance.
The implementation avoids dividing by a possibly zero tidal overlap.

## Formula corrections and confirmations

The unit STF basis fixes the spherical-harmonic normalization and all factors
of two. With E=Hessian(Phi), the stable linear response is Q=-lambda E.
The original binary code already uses these consistent conventions.

The cubic pressure and self-gravity functionals were confirmed. In identical
eigenfunction normalization our energy coefficient K is -2 times Schenk's
projected quadratic-acceleration coefficient. The quadratic physical
quadrupole adds three source/readout contributions to the static response.
For one canonical multiplet,

```
lambda2 = kappa*c^3/(8*omega^6) - 3*beta*c^2/(4*omega^4).
```

Keeping only the intrinsic cubic term misses the second term. The complete
two-frequency kernel and conversion to physical-Q EFT coefficients are in
`nonlinear-theory.md`. Independent force derivatives, rotations, static
scaling, time reversal, and conservation tests exercise this convention.

## Matched demonstration runs

Both models start from identical positions, velocities and zero mode states.
Errors below use a fixed orbital reference scale and the initial total
angular momentum. Strain and Jacobians are sampled estimates.

| Run | Peak-normalized quadrupole change | Relative energy drift | Relative J drift | Maximum sampled strain |
|---|---:|---:|---:|---:|
| Bound binary, f multiplets | 3.606% | 4.20e-15 | 3.40e-15 | 0.0606 |
| Bound binary, 11 radial modes per star | 3.571% | 6.19e-15 | 2.59e-15 | 0.0502 |
| Encounter, f multiplets | 3.301% | 2.66e-12 | 2.78e-15 | 0.0662 |

The minimum sampled material Jacobian across these examples is 0.9666.
Cubic internal energy stays below 0.78% of harmonic mode energy. These checks
support weak-strain use for these runs, without establishing a global bound.
The separate capture CLI test reaches its outgoing-radius event and passes
energy/angular-momentum checks with the corrected nonlinear phase bounds.

The saved trajectories, metadata, numerical comparisons, and plot are in
`results/nonlinear/`. Reproduce them using `nonlinear-quickstart.md`.

## Calibration and scope

The source MESA exports supply pressure and Gamma1 but not its required
adiabatic density derivative. The included coefficients use the explicitly
declared fixed-Gamma1-per-material-element EOS completion. Supply that
derivative to perform matching for a specified nonlinear EOS. The results
above are conditional predictions of this completion.

For the 0.15-solar-mass star, source pressure, Gamma1 and density agree with
the recovered background to roundoff. Coarsening the 383-point grid to 192
points changes the total f cubic coefficient by 0.0253% and the 11-mode tensor
norm by 0.248%. These sensitivity estimates do not replace a higher-resolution
stellar model. An independent quadratic-energy reconstruction differs from
the saved f frequency squared by about 0.215%, and by up to 0.702% for the
retained p modes on this grid. This residual is documented in the pressure
audit and limits claims of continuum coefficient accuracy.

The upgrade retains leading weak nonlinear quadrupole tides and
monopole--quadrupole orbital coupling. It excludes l=0,4 daughter networks,
quartic saturation, dissipation, mass loss, and quadrupole--quadrupole orbital
coupling. Conservative first-pass binding is not permanent capture.

## Independent reviews

| Review | Record |
|---|---|
| Response, STF normalization and independent gravity cross-check | `audits/nonlinear/response.md` |
| Material pressure expansion and stellar-grid sensitivity | `audits/nonlinear/pressure.md` |
| Self-gravity, interfaces and orbital conservation | `audits/nonlinear/gravity.md` |
| Nonlinear source/readout and deformation metrics | `audits/nonlinear/source.md` |
| Hamiltonian derivatives, initialization and numerical conservation | `audits/nonlinear/numerics.md` |

Primary derivations are cited in the theory and review records. The earlier
64-task audit and saved linear outputs remain historical records.

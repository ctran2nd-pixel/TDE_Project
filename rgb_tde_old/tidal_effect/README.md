# Conservative binary dynamical tides

`bintides` evolves a Newtonian binary and its retained, real \(\ell=2\)
stellar modes from one canonical Hamiltonian.  The linear baseline is

\[
H=H_{\rm orbit}+\tfrac12\sum(p:p+\omega^2u:u)+\tfrac12\sum_AQ_A:\mathcal E_A.
\]

The supported nonlinear extension adds the matched cubic potential \(V_3\)
and quadratic quadrupole \(Q_2\) consistently to mode forcing, orbital
backreaction, energy, and diagnostics.  With zero nonlinear coefficients it
recovers the linear equations to floating-point precision.

## Setup and quick validation

Install the canonical dependencies, then run from this directory:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. python -m pytest tests/test_binary_nonlinear_couplings.py
PYTHONPATH=. python scripts/nonlinear_twin_run/pipeline/twin_run.py \
  --scenario bound --modes 2 --periods 0.1 --out /tmp/bintides-p2
```

The final command is a lightweight numerical validation.  It writes a fresh
directory and does not touch the historical `results/nonlinear_twin_run/`
outputs.  The notebook interface is
[`scripts/nonlinear_twin_run/notebook/twin_run.ipynb`](scripts/nonlinear_twin_run/notebook/twin_run.ipynb).

## Input contract and limits

The copied inputs contain 28 MAMS main-sequence MESA/GYRE stellar models. Each has the GYRE
background/eigenfunctions needed for retained \(\ell=2\) matching and MESA's
adiabatic \(\Gamma_1'\).  They do not contain \(\Gamma_1''\).  The matcher
therefore defaults to cubic couplings; direct quartic matching requires an
explicit named closure and is exploratory.  The default second-order gate is
strict (functional diagonal and normalized off-diagonal errors, and variational
diagonal errors, all at most `1e-3`), so the bundled solar g/f/p1 sets are
rejected by default. Resolve the background/eigenmode consistency discrepancy
before using those sets for production predictions; a tolerance override is
explicit, recorded, and exploratory only. The default single-multiplet solar
p2 case passes this gate but is not a converged stellar-tide calculation.

The current input audit covers 3,070 GYRE detail files across degrees
`l=0,2,4`; their frequencies agree with their summary records. All 28 copied
MESA EOS tables pass the mass, radius, density, and `Gamma_1` identity checks,
including both material sides at duplicate-radius interfaces.

`bintides` and the nonlinear twin pipeline use the repository's main-sequence
inputs. For each `<star>`, GYRE modes and background are read from
`mesa_project/results/gyre_results/mams/<star>/`, and the EOS derivative table used by
nonlinear matching is the canonical MESA model's
`mesa_project/mesa/mams/models/<star>/pulse_extras.dat`. The `<star>.mesa` in
the GYRE directory is a byte-identical copy of the canonical model
(`results/gyre_results/mams/mesa_sources.json` records the hashes), so linear and
cubic binaries share the same `Star`/`TidalBody` input. `BINTIDES_STAR_DIR` or
an explicit `star_dir=` / `--star-dir` selects another GYRE collection, and
`--eos-path` another EOS table.

| Requirement | Current status |
| --- | --- |
| Cubic EOS derivative `dGamma1_dlnRho_s` | Present in all 28 `pulse_extras.dat` tables. |
| Quartic EOS derivative `d2Gamma1_dlnRho2_s` | Missing; requires a second thermodynamic derivative at fixed entropy and composition, not a radial derivative. |
| Background/eigenmode consistency | The solar g-mode functional reconstruction differs by roughly 0.9–2.4%; this must be resolved and checked under mesh refinement. |
| Dynamic `l=0,4` daughters | GYRE files exist, but mixed-degree coupling and evolution are not implemented in this solver. |

Radial-resolution, retained-mode, and integration-tolerance convergence remain
necessary before interpreting a run as a stellar prediction. This audit does
not cover RGB or white-dwarf models outside the copied MAMS input set.

The optional `matching.elimination` routines are experimental intrinsic-V4
diagnostics.  They are intentionally blocked in production matching because a
reduced Hamiltonian also needs the induced quadrupole and external-field
terms.  No dynamic \(\ell=0,4\) daughter modes, full-fluid nonlinear response
beyond the retained-\(\ell=2\) Galerkin polynomial, spin evolution, damping,
or mass transfer is implemented.

Coefficient caches record input hashes, matching policy, gate values, and a
coefficient content hash.  A changed source, closure, numerical policy, or
coefficient array is refused instead of being silently reused.

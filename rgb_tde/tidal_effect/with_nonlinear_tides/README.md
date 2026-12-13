# Historical tidal solver and current stellar inputs

The maintained linear and nonlinear calculation is
[`bintides`](../bintides), extending the same linear Hamiltonian, stellar
loader, units, and canonical mode coordinates. Start with the
[project README](../README.md) and the
[linear/nonlinear comparison notebook](../scripts/nonlinear_twin_run/notebook/twin_run.ipynb).

This directory has two distinct roles:

- `binary_tides/`, `examples/`, `results/`, and the documentation below preserve
  the earlier implementation and its reference calculations. Their tests do
  not validate the maintained `bintides` implementation or its current inputs.
- The current MESA profiles and GYRE outputs used by `bintides` are in
  `mesa_project/mesa/mams/models/` and `mesa_project/results/gyre_results/mams/`
  (made by `make_gyre_data.py`). These include the first adiabatic derivative of
  `Gamma_1`; the older statements below about missing derivatives describe
  the historical converted `data/*.npz` models, not these current files.

The two implementations' coefficient archives have different conventions and
must not be interchanged. The current workflow checks stellar input identity,
EOS assumptions, and coefficient identity before using a cache.

## Historical implementation documentation

Read `examples/minimal_binary.py` first. It shows the complete calculation in
one short file. Read `binary_tides/system.py` next for the physical equations.

The code evolves the relative orbit and both stars' quadrupole modes from a
common Hamiltonian, including tidal backreaction on the orbit. The original
linear solver and weak nonlinear extensions through cubic or quartic stellar
potential energy are available.

## Nonlinear tides

For the quartic extension, start with `docs/quartic-quickstart.md` and
`docs/quartic-theory.md`.
The matched example retains all five components of one f-mode multiplet per
star and includes both pressure and perturbed self-gravity at fourth order.
The evolution also accepts externally supplied general multi-mode quartic
tensors. The bundled eleven-radial-mode coefficient file remains cubic.

```bash
python -m examples.quartic_comparison --case all --refine
python plot_quartic_comparison.py
```

Quartic coefficients are matched to stellar eigenfunctions and explicit EOS
data. A positive quartic potential is checked where it can be certified.
Fourth order alone does not guarantee boundedness, and a bounded polynomial
does not extend a weak-deformation model to disruption or mass loss.

The cubic implementation remains available for comparisons.
Start with `docs/nonlinear-quickstart.md` and `docs/nonlinear-theory.md`.
The extension includes the intrinsic cubic pressure/self-gravity potential,
the quadratic physical mass quadrupole, its tidal forcing, and consistent
orbital backreaction. Complete five-component multiplets are retained.

```bash
python -m examples.nonlinear_comparison --modes f --case all
python -m examples.nonlinear_comparison --modes all --case binary
```

The shipped nonlinear coefficients for the 0.15-solar-mass star are calculated
from its eigenfunctions and background with an explicit **fixed-Gamma1 per
material element EOS closure**. The original MESA export lacks the adiabatic
density derivative of Gamma1, so these are conditional model coefficients.
`build_nonlinear_couplings.py --dgamma-file ...` accepts that derivative for
EOS-calibrated matching. Missing data are never inferred from linear overlaps.

`results/nonlinear/` contains the new paired runs. Existing files directly in
`results/`, the older reports, videos, and numbered 64-task audits describe the
historical linear model. The five cubic reviews are in `audits/nonlinear/`.
The quartic audit is in `audits/quartic.md`, and the new runs are in
`results/quartic/`.

## Run

Use Python 3.10 or newer. From this directory:

```bash
python -m pip install -r requirements.txt
python -m examples.minimal_binary
```

To reproduce both supplied examples and their point-mass controls:

```bash
python run_examples.py --case all
```

The two examples can also run independently:

```bash
python -m examples.bound_binary
python -m examples.tidal_capture
```

The defaults use two identical `MAMS0p15Msun` stars. Each has mass
0.15 solar masses, radius 0.1851262271 solar radii, and eleven quadrupolar
radial modes. The bound case runs for eight initial Kepler periods. The
capture case follows the first incoming and outgoing passage.

## Reading order

| File | Responsibility |
|---|---|
| `examples/minimal_binary.py` | Load stars, set an orbit, integrate, save |
| `binary_tides/system.py` | Tidal field, quadrupoles, orbital force, mode equations |
| `binary_tides/star.py` | Stellar data, normalization, static response, validation |
| `binary_tides/initial_conditions.py` | General, eccentric, encounter, and periodic circular states |
| `binary_tides/integrate.py` | Adaptive integration and event detection |
| `binary_tides/diagnostics.py` | Energies, angular momenta, and stellar deformation |
| `binary_tides/result.py` | Numerical output and file saving |
| `binary_tides/tensors.py` | Five-component STF tensor basis |
| `binary_tides/units.py` | Physical unit conversions |
| `examples/bound_binary.py` | Bound simulation, control, and pericenter advance |
| `examples/tidal_capture.py` | Encounter, control, and endpoint capture diagnostics |

The numerical state is

```python
state = np.concatenate((position, velocity, u.ravel(), p.ravel()))
```

Position and velocity each have shape `(3,)`. The arrays `u` and `p` each
have shape `(n_modes, 5)` and are flattened at the ODE boundary. The
coordinate `u` is the canonically normalized mode amplitude and `p = du/dt`.
The frequency `omega` and coupling `c` retain the notation of `THEORY.md`.
Two stars with eleven modes each have 226 state entries.

The equations in `rhs()` are written as four explicit steps:

```python
position_dot = velocity
velocity_dot = point_mass_acceleration + tidal_acceleration
u_dot = p
p_dot = restoring_force + tidal_force
```

Each module documents its units and array shapes. Functions that implement
normalizations or contractions include the corresponding physical formula.
The same functions are used for equal and unequal stars.

## Change a simulation

```bash
python run_examples.py --help
python run_examples.py --case binary --star1 MAMS0p15Msun --star2 MAMS0p3Msun --a-rstar 12 --eccentricity 0.2 --periods 2 --output results_unequal
python run_examples.py --case capture --vinf-kms 20 --rp-rstar 3.5 --output results_trial
```

All radius ratios on the CLI refer to the first star. Its dynamical time sets
the maximum-step unit. The 25 supplied stellar models are in `data/`.
Running the simulations requires neither MESA nor GYRE nor h5py.

## Density plots and videos

The supplied output is in `results/`, `report.html`, and `videos/`.

```bash
python make_figures.py --gif
python make_report.py
python render_density_movies.py --root . --case binary
python render_density_movies.py --root . --case capture
```

Movie encoding requires FFmpeg with libx264 on PATH. Add `--preview` to render
stills. The visualization code is separate from the simulation:

| File | Responsibility |
|---|---|
| `visualization/density.py` | Displacement and first-order material density |
| `visualization/movie.py` | Saved-state interpolation, camera, and frame layout |
| `visualization/style.py` | Fonts, colors, and drawing primitives |
| `visualization/video.py` | CLI and FFmpeg encoding |

The density is reconstructed from the saved modes using
`rho_L = rho_0 * (1 - div(xi))` and the map `x = r + xi`.
`videos/README.txt` documents the density definition and time windows.

## Tests and provenance

```bash
python -m unittest discover -s tests -v
```

The original 22 physics, initialization, and serialization tests are retained.
Two additional tests rerun the complete examples and compare both coupled
and point-mass trajectories with frozen samples from the original outputs.
These tests use temporary directories and preserve `results/`.

The final quartic suite passes 78 tests, comprising all 58 tests in the cubic
package and 20 new checks. The complete run is recorded in
`audits/quartic-test-log.txt`.

`docs/trajectory-comparison.json` records the full-array comparison performed
during this refactor. In that environment all four trajectories' saved time,
state, and diagnostic arrays were bitwise identical to the pre-refactor data.

The existing import `from binary_tides import BinaryTideCalculator` remains
valid. `BinaryTideCalculator` is an alias of the clearer name `BinarySystem`.
Output array names, state ordering, command-line options, and stellar models
retain their earlier conventions.

`THEORY.md` contains the formalism. `PROVENANCE.json`, `legacy/`, and `audits/`
retain the original source attribution and historical checks. The earlier
model notes are preserved in `docs/original-model-notes.md`. Their references
to `binary_tides.py` refer to the pre-refactor implementation.

The stellar backgrounds are spherical and nonrotating. Dynamics are Newtonian
and undamped at monopole--quadrupole interstellar order. The nonlinear options
are small-strain truncations in the retained l=2 subspace. They do not include
the full l=0 and l=4 daughter response, mass loss, or permanent capture.
See `THEORY.md` for the linear baseline, `docs/nonlinear-theory.md` for cubic
terms and `docs/quartic-theory.md` for fourth-order matching and boundedness.

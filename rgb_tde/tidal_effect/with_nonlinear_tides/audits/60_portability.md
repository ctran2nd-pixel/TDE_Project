# Audit 60 — Runtime portability and dependency isolation

Status: passed for the tested runtime. No source change was required.

## Scope

Reviewed the main solver, example runner, report generator, figure generator,
stellar-data converter, dependency files, and README. Historical audit scripts
and `legacy/` are not runtime dependencies of the new coupled solver.

## Dependency and path review

The solver imports only the Python standard library, NumPy, and SciPy. The
example runner and offline HTML report generator add no scientific dependency.
Plotting uses Matplotlib, with Pillow needed for GIF output. `requirements.txt`
declares these dependencies. No main runtime source file contains an absolute
workspace path or a reference to the original extraction or `validation_deps`.

Model loading resolves `data/` relative to `binary_tides.py`, and callers can
explicitly supply a different data directory. Default output paths resolve
relative to their source scripts. The packaged NPZ model files are sufficient
for runtime use. A minimal run needs only the selected model NPZ file, while
the full distributed package includes all 25 supplied models.

The optional converter imports h5py and NumPy. Its separate
`requirements-build.txt` declares them. Rebuilding data requires the original
PerTDE source directory, supplied explicitly with `--source`. This is
documented and is independent of running the packaged model data. The
converter uses compatible NumPy 1.x/2.x trapezoidal integration dispatch.

All five Python source files parse with Python 3.10 grammar. The actual
isolated execution used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0,
Matplotlib 3.10.8, and Pillow 12.3.0. This audit does not claim that the
minimum dependency versions were each installed and executed. Version ranges
support installation, while reproducing the last floating-point bit would
require the same numerical environment.

## Isolated execution

Created a fresh temporary directory and copied only:

- `binary_tides.py`
- `run_examples.py`
- `make_report.py`
- `make_figures.py`
- `requirements.txt`
- `data/MAMS0p15Msun.npz`

No original HDF5 data, legacy source, existing results, or validation dependency
directory was copied. Every subprocess ran in Python isolated mode (`-I`),
with `PYTHONPATH` removed. A meta-path import guard explicitly rejected
`h5py`, `pygyre`, and `astropy` imports. These subprocesses all succeeded:

1. `run_examples.py --case all --modes f --periods 0.1 --start-rstar 10 --rtol 1e-9 --atol 1e-12 --max-step-dyn 0.3`
2. `make_report.py --maximum-frames 121`
3. Import of `make_figures`.

The short bound run lasted 2139.0711 s. Its maximum absolute Hamiltonian
error was 6.94e-18 in code energy units and relative angular momentum error
was 5.25e-16. The capture run reached its outgoing-radius event at 9264.7912 s,
with orbital energy changing from +1.21538695e-5 to -6.37384729e-5.
Its absolute Hamiltonian error was 2.80e-13 and angular momentum error
was 1.86e-12. These are deliberately shortened portability checks using
f modes and a smaller start radius, not replacements for the final all-mode
scientific simulations. The resulting standalone HTML contained 104507 bytes.

Machine-readable execution evidence is in `60_portability.json`. A fresh
archive extraction and full end-to-end package check belongs to audit 63.

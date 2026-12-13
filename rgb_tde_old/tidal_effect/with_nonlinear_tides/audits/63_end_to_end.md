# Audit 63: reproduction from an independently extracted archive

Status: PASS.

A staging ZIP was built from the frozen package source and its bundled NPZ stellar models, then extracted into a new temporary directory. All existing `results/` files, the generated HTML, GIFs, audit material, bytecode, and obsolete `*_initial` snapshots were excluded. Therefore the numerical trajectories, figures, and HTML checked here were generated afresh. The original PerTDE HDF5/GYRE files were not supplied to the extracted copy.

The final staging archive is `/tmp/pertde-audit63-edx05a1i/PerTDE-binary-stage.zip`. The extraction is `/tmp/pertde-audit63-edx05a1i/extracted/PerTDE-binary`. This archive is an audit intermediate, not the final delivery archive.

## Commands and outcome

Commands were executed with the extracted package as the working directory and the inherited `PYTHONPATH` removed. No installation or network command was run.

| Command | Result |
|---|---|
| `python -m unittest discover -s tests -v` | All 22 tests passed |
| `python run_examples.py --case all` | Both coupled simulations and both point-mass controls completed |
| `python make_figures.py --case all` | Both overview PNGs and PDFs regenerated |
| `python make_report.py` | Offline `report.html` regenerated |

Every command returned exit code zero. All 14 expected result or report files were present and nonempty. The imported solver path was inside the extracted copy. Importing the solver loaded neither `h5py` nor `pygyre`. The active simulation and plotting sources depend on the bundled NPZ data and do not invoke the optional original-data converter. The HTML contains no external script or stylesheet dependency.

## Numerical comparison

The rebuilt summary was compared against the frozen package's current summary using `abs(actual-reference) <= 1e-14 + 1e-10*abs(reference)`. All compared numeric values were exactly equal at the saved JSON precision in this environment.

For both cases the comparison covered initial and final orbital energies, the two final mode energies, final interaction energy, duration, and every pericenter radius and time. It additionally covered the binary's mean apsidal advance, the capture endpoint phase bound and phase-robust upper orbital energy, and the corresponding Boolean classification fields.

The capture reproduced `E_orb,out = -6.476418381787252e-5` in code units, with the endpoint upper bound `-6.473979501096199e-5`. First-passage capture and endpoint phase-robust binding are true. Permanent capture remains false. The bound binary reproduced `E_orb,final = -0.010134198394354128` and mean apsidal advance `0.7198502942356563` degrees per orbit.

Source hashes confirmed no Python source changed during reproduction.

## Tested environment and limits

The tested environment was Python 3.12.14 on Linux, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, and Pillow 12.3.0. This is one installed dependency combination, not a supported-version matrix or a fresh dependency installation.

GIF creation was intentionally not repeated. This audit verifies figure/report generation and file presence. Separate visualization audits inspect their rendering. Audit reports and final packaging metadata were excluded from the staging archive and may be added to the final delivery without changing the simulation.

An initial audit-only archive filter matched the substring `_initial` and accidentally excluded `test_initialization.py`. The explicit 22-test guard detected the omission. The filter was corrected to match only a filename stem ending in `_initial`, and the entire archive/extract/test/simulate/render sequence was rerun successfully. No package source change was needed.

Machine-readable evidence is in `63_end_to_end.json`, with per-command logs and the reproducible harness `63_end_to_end_runner.py` alongside it.

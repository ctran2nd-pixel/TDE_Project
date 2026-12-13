# Audit 59: CLI runtime and working-directory independence

Scope: run the actual simulation CLI from a directory outside the project, using its absolute script path and both relative and absolute custom output directories. Test representative mode selections and invalid arguments. No project source files were changed.

## Result

All 12 commands behaved as expected. Four short simulations completed, six invalid simulation commands failed, and the optional converter's help and required-source checks passed. Machine-readable outcomes are in `59_cli_reproduction.json`. The reproducible runner and raw logs are temporary audit work products outside the deliverable project.

| Invocation | Result |
|---|---|
| Binary, `--modes f --periods 0.03`, relative custom output | Success, 1 mode per star, binary and point-mass outputs |
| Binary, `--modes g --periods 0.01`, relative custom output | Success, 0 modes for this low-mass model, Kepler limit |
| Capture, `--modes none --start-rstar 10 --vinf-kms 20`, absolute output | Success, outgoing-radius event, positive final orbital energy |
| Capture, `--modes f --start-rstar 10 --vinf-kms 20`, relative output | Success, outgoing-radius event, positive final orbital energy |
| Invalid `--case` and `--modes` | Argparse exit code 2, explicit allowed choices |
| Eccentricity 1.1, negative periods, zero max step | Exit code 1 with explicit ValueError |
| Unknown stellar model | Exit code 1, FileNotFoundError gives the expected data path |
| Converter `--help` | Exit code 0 |
| Converter without `--source` | Argparse exit code 2, required argument identified |

The f-mode capture trial ended with `E_orb = 2.26994437595e-6` in global code units. It was correctly labeled as not captured. This short-start trial only validates CLI behavior and is not an alternative convergence claim for the final capture example.

## Paths and dependencies

`Star.load` locates its bundled models relative to `binary_tides.py`, not the process working directory. The CLI's default results directory is also relative to its script. User-provided relative `--output` paths resolve from the caller's working directory, which is the normal CLI behavior. The script imports the adjacent solver successfully when invoked by absolute path.

Runtime imports are NumPy and SciPy plus Python's standard library. Matplotlib and Pillow are used by the optional figures. Rebuilding raw data requires NumPy and h5py, declared separately in `requirements-build.txt`. The converter was exercised with the already installed isolated validation dependencies, without installation or network access. It requires `--source`, has no hardcoded input root, and its default output is script-relative `data/`.

## Non-blocking limitations

`--case binary` and `--case capture` each write a `summary.json` containing only the selected case. Reusing one output directory in separate single-case invocations therefore replaces the summary rather than merging it. The other case's trajectory files remain. Users should use `--case all` to regenerate the complete default report dataset or use distinct output directories for trials.

For this fully convective 0.15-solar-mass model, `--modes g` selects an empty spectrum and correctly produces the point-mass limit. It does not warn that no g modes are available. The output `mode_orders` makes the selection explicit.

Physical input failures show normal Python tracebacks rather than a polished one-line argparse message. The final errors still identify the reason and fail before writing simulation output. The raw-data converter imports h5py before parsing arguments, so its help requires the documented optional build dependency.

No blocking portability or CLI runtime issue was found.

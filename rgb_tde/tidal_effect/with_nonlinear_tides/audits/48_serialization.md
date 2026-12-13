# Audit 48: result serialization and reconstruction

**Status: PASS after two root-applied corrections.** This is a focused input/output audit, not an independent validation of every physical equation.

The probe integrated an unequal-mass system with all 11 modes of `MAMS0p15Msun` and the single f mode of `MAMS0p3Msun`. The saved state has shape `(126, 7)`. It used the default infinite integration step ceiling, which is recorded as JSON `null`.

## Concrete findings and corrections

1. Before correction, `Simulation.save("custom.data")` created `custom.data.npz` and `custom.json`. A consumer deriving the JSON filename from the actual NPZ filename could not find the metadata. The root now normalizes the destination by appending `.npz` when necessary and derives the JSON name from the normalized path. The save method returns that normalized NPZ path.
2. Before correction, metadata containing `NaN` was accepted by `json.dumps` and produced a file rejected by a strict JSON parser. The root now serializes metadata with `allow_nan=False` before writing either result file. A rejected NaN or infinity leaves neither output file behind.

## Verified behavior

| Check | Result |
|---|---|
| Explicit `.npz` destination | Correct NPZ/JSON pair |
| Destination without a suffix | Correct NPZ/JSON pair |
| Destination with another suffix | Correct `custom.data.npz` / `custom.data.json` pair |
| Time and state arrays | Bit-exact roundtrip |
| All diagnostic arrays | Bit-exact roundtrip |
| `allow_pickle=False` loading | Successful, all saved arrays have numeric dtypes |
| Default infinite `max_step` | JSON `null` |
| Mode ordering | Exact preservation of both stars' `n_pg` order |
| Recreated bundled stars and saved state | Every recomputed diagnostic matches exactly |
| Saved initial state | Exact match to the state supplied to the integrator |
| NaN and either signed infinity in metadata | Rejected before either output file is written |

Three regression tests were added in `tests/test_io.py`. They pass using:

```text
python -m unittest discover -s tests -p test_io.py -v
Ran 3 tests in 0.029s
OK
```

The independent probe and its before/after measurements are in `audit_tmp_48/check_io.py`, `audit_tmp_48/measurements_before_fix.json`, and `audit_tmp_48/measurements.json`, relative to the work directory containing this audit folder.

## Reconstruction scope

The output is reconstructible with the supplied code and unchanged bundled stellar files. Names and mode orders select the original eigenfunctions, frequencies, norms, and overlaps, while the NPZ contains the complete sampled orbit and canonical mode state. Different mode counts on the two stars were tested explicitly.

The NPZ/JSON pair alone is not a self-contained custom stellar model. It does not embed the frequencies, norms, overlaps, density profiles, eigenfunctions, or a hash of each selected input model. An in-memory `Star` whose overlap or eigenfunctions have been modified cannot in general be reconstructed from its unchanged name and mode orders. Preserve such custom model data separately. Likewise, the state layout and STF basis are defined by the accompanying solver rather than by a versioned schema inside the NPZ. These limitations do not affect the delivered named-model workflow.

No production result files were overwritten by this audit. Temporary probes were confined to `audit_tmp_48`.

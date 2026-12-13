# Audit 57 — documentation and code correspondence

This focused review checked `README.md` and `THEORY.md` against `binary_tides.py`, `run_examples.py`, the converted-data manifest, the saved main-case metadata, and the interior-strain audit. It included the updated circular-branch algorithm. Only these two documentation files and this audit record were edited.

## Corrections made

- Repaired escaped closing math delimiters around the README time and energy units.
- Removed nested inline-math delimiters from the display equation defining the state vector and restored the stellar label on the mode coordinates.
- Converted plain parenthetical expressions for the energy floor and angular degree into valid inline TeX.
- Documented that `Simulation.save` does not serialize complete custom `Star` models. A custom run requires its background, eigenfunctions, frequencies, and normalization data to be preserved separately.
- Updated the circular initializer description to use only nonzero-coupling resonances, a floating-point endpoint below the first coupled pole, and the interior maximum of the concave residual when needed to bracket the first root. Removed the obsolete `0.499 min(omega)` description.
- Added the circular radial-event qualification. Roundoff roots of an identically zero radial velocity are not physical pericenters and cannot define apsidal advance.
- Preserved the README's approximately 0.19 sampled interior-strain qualification and added it to THEORY. This estimate has finite spatial and temporal sampling and does not establish the accuracy of linear hydrodynamics.
- Described the endpoint Cauchy–Schwarz result as an upper bound. It need not be attained by changing phases of the particular evolved mode mixture at fixed individual mode content.
- Clarified that the STF displacement representation belongs to this extension, while the radial eigenfunctions come from PerTDE.

## Correspondence checks

| Item | Result |
|---|---|
| STF basis ordering and state layout | Matches `BASIS`, `unpack`, and the stellar mode ordering |
| Canonical normalization | `K = 8 pi M Rstar^2 N / 15` and `c^2 = 32 pi M Rstar^2 D^2 / (15 N)` match the code |
| Mode forcing | `pdot = -omega^2 u - c E / 2` matches the Hamiltonian and `rhs` |
| Orbital force | Companion masses, reduced mass, sign, radial power, and factor 5/2 match `acceleration` |
| Conserved energy | Includes orbital, oscillator, and interaction terms with the same signs |
| Mode angular momentum | Tensor factor 2 agrees with the canonical Noether expression and implementation |
| Static response | `lambda = sum(c^2 / (2 omega^2))`, the `k2` convention, and the static radial force agree |
| Exact circular response | Constant and twice-orbital-frequency STF components agree with the implemented state |
| Surface bound | Operator norm of the radial tensor and eigenvalue spread of the horizontal tensor agree |
| Data and physical units | Global solar units, dimensionless stellar radius grid, physical density unit, and GYRE frequency conversion agree |
| Error normalizations | Reference scale and actual exchange scale are distinguished and both use the documented floor |
| Main-case statements | Durations, pericenters, outgoing orbital energy, inferred return period, and state dimension agree with saved metadata at quoted precision |
| Capture scope | First-pass classification, finite output radius, missing return passage, and absence of permanent-capture evidence are stated |

The two Markdown files pass a syntax check for matching inline and display math delimiters, absence of nested math delimiters, absence of doubled delimiter escapes, and balanced unescaped TeX braces. This was a source-syntax check, not a browser rendering test.

No claim about completion of all 64 audits was added. This record describes one focused documentation review and does not independently validate every numerical trajectory.

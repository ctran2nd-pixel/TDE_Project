# Readability refactor

The original single-file solver has been separated by physical responsibility.
The new public name is `BinarySystem`, with `BinaryTideCalculator` retained as
an alias. The constructor validates each star, collects its mode coefficients,
and defines the state slices. The equation methods remain together in
`binary_tides/system.py`.

Initial-state construction, integration, diagnostic calculations, and saving
have separate modules. The public methods on `BinarySystem` delegate to these
functions without duplicating their implementations. The simulation core uses ordinary
functions and three classes, with no inheritance framework or plugin registry.

The two experiments are independent Python modules. The root CLI translates
arguments into calls to these examples. The short `minimal_binary.py` shows
the physical workflow without control runs or report metadata.

The video renderer has also been split into density reconstruction, styling,
frame composition, and encoding. The density map and physical displacement
amplitudes retain the original definitions.

During the refactor, both complete default experiments and both controls were
rerun and every saved NumPy array was compared to its original counterpart.
All were bitwise equal in the checked environment. The numeric comparison is
in `trajectory-comparison.json`. Runtime measurements naturally differ.

The frozen regression samples in `tests/reference/` were selected from the
original output before changing the solver. Their provenance file records the
original solver hash and input-output archive hashes. The full original saved
examples are also retained in `results/`.

The pre-refactor 425-line walkthrough applies to the earlier package. The new
reading order and current module responsibilities are in the root README.

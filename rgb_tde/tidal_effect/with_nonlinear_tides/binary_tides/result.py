"""Simulation output and its on-disk representation."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class Simulation:
    """A sampled trajectory and its diagnostics.

    t has shape (number of samples,).
    y has shape (state dimension, number of samples).
    diagnostics contains observable arrays with time on their first axis.
    metadata records units, model choices, events, and conservation errors.
    """

    t: np.ndarray
    y: np.ndarray
    diagnostics: dict
    metadata: dict

    def save(self, path) -> Path:
        """Write numerical arrays to .npz and readable metadata to .json."""
        path = Path(path)
        if path.suffix != ".npz":
            path = Path(str(path) + ".npz")

        # Validate metadata before creating either output file.
        metadata_json = json.dumps(self.metadata, indent=2, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        diagnostic_arrays = {
            f"diag_{name}": values for name, values in self.diagnostics.items()
        }
        np.savez_compressed(path, t=self.t, y=self.y, **diagnostic_arrays)
        path.with_suffix(".json").write_text(metadata_json)
        return path

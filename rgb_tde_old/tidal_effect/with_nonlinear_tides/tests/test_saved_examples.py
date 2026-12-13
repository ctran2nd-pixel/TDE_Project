"""Compare complete reruns with frozen samples from the pre-refactor outputs.

The reference data are independent of the current results/ directory. Each
example includes its point-mass control. Temporary output is removed afterward.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from examples import bound_binary, tidal_capture

REFERENCE_DIRECTORY = Path(__file__).parent / "reference"


class SavedExampleTests(unittest.TestCase):
    def compare_trajectory(self, output, case):
        with np.load(output / f"{case}.npz") as actual:
            with np.load(REFERENCE_DIRECTORY / f"{case}.npz") as reference:
                indices = reference["sample_indices"]
                self.assertEqual(set(actual.files), set(reference.files) - {"sample_indices"})
                for name in actual.files:
                    sampled = actual[name][:, indices] if name == "y" else actual[name][indices]
                    # Permit floating-point changes across SciPy/platform versions.
                    assert_allclose(
                        sampled,
                        reference[name],
                        rtol=2e-10,
                        atol=2e-12,
                        err_msg=f"{case}, {name}",
                    )

    def test_bound_binary_matches_original_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            bound_binary.run(output=output)
            self.compare_trajectory(output, "binary")
            self.compare_trajectory(output, "binary_point_mass")

    def test_encounter_matches_original_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = tidal_capture.run(output=output)
            self.assertEqual(result.metadata["termination"], "outbound_radius")
            self.assertTrue(result.metadata["first_pass_capture"])
            self.compare_trajectory(output, "capture")
            self.compare_trajectory(output, "capture_point_mass")


if __name__ == "__main__":
    unittest.main()

"""Serialization regression checks for saved simulation results."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binary_tides import BinaryTideCalculator, Simulation, Star


def read_strict_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")
    return json.loads(path.read_text(), parse_constant=reject_constant)


class SerializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Different stars and different mode counts exercise the saved ordering.
        cls.stars = (Star.load("MAMS0p15Msun", modes="all"),
                     Star.load("MAMS0p3Msun", modes="f"))
        cls.calc = BinaryTideCalculator(*cls.stars)
        cls.initial = cls.calc.eccentric_initial_state(4*cls.calc.contact_radius, 0.15)
        cls.result = cls.calc.run(cls.initial, 0.1, samples=7)

    def test_paths_and_exact_array_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            for filename, expected in (("result.npz", "result.npz"),
                                       ("extensionless", "extensionless.npz"),
                                       ("custom.data", "custom.data.npz")):
                with self.subTest(filename=filename):
                    path = self.result.save(Path(directory)/filename)
                    self.assertEqual(path, Path(directory)/expected)
                    metadata = read_strict_json(path.with_suffix(".json"))
                    self.assertIsNone(metadata["max_step"])
                    self.assertEqual(metadata["mode_orders"], [s.n_pg.tolist() for s in self.stars])
                    with np.load(path, allow_pickle=False) as saved:
                        assert_array_equal(saved["t"], self.result.t)
                        assert_array_equal(saved["y"], self.result.y)
                        for name, values in self.result.diagnostics.items():
                            assert_array_equal(saved[f"diag_{name}"], values)
                        self.assertTrue(all(saved[name].dtype.kind in "biufc" for name in saved.files))

    def test_invalid_json_metadata_rejected_before_any_write(self):
        with tempfile.TemporaryDirectory() as directory:
            for i, value in enumerate((float("nan"), float("inf"), float("-inf"))):
                with self.subTest(value=value):
                    simulation = Simulation(self.result.t, self.result.y, self.result.diagnostics,
                                            {**self.result.metadata, "invalid_value": value})
                    path = Path(directory)/f"invalid_{i}.npz"
                    with self.assertRaises(ValueError):
                        simulation.save(path)
                    self.assertFalse(path.exists())
                    self.assertFalse(path.with_suffix(".json").exists())

    def test_bundled_models_reconstruct_diagnostics_and_mode_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.result.save(Path(directory)/"reconstruct.npz")
            metadata = read_strict_json(path.with_suffix(".json"))
            stars = []
            for name, orders in zip(metadata["star_names"], metadata["mode_orders"]):
                star = Star.load(name)
                selected = np.array([np.flatnonzero(star.n_pg == n)[0] for n in orders], dtype=int)
                stars.append(replace(star, omega=star.omega[selected], n_pg=star.n_pg[selected],
                                     N=star.N[selected], D=star.D[selected],
                                     xi_r=star.xi_r[selected], xi_h=star.xi_h[selected]))
            reconstructed = BinaryTideCalculator(*stars)
            with np.load(path, allow_pickle=False) as arrays:
                assert_array_equal(arrays["y"][:, 0], self.initial)
                diagnostics = reconstructed.diagnostics(arrays["t"], arrays["y"])
                for name, values in diagnostics.items():
                    assert_array_equal(values, arrays[f"diag_{name}"])


if __name__ == "__main__":
    unittest.main()

"""Small independent identities and explicit failures; no simulations or copies of archives."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "pipeline/diagnostics.py"
spec = importlib.util.spec_from_file_location("mesa_diagnostics", MODULE)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


class DiagnosticChecks(unittest.TestCase):
    def test_known_two_mode_gate_and_matrix_corruption(self):
        # Frequencies 2,3: diagonal omega^2, normalized cross term .06/(2*3)=.01.
        # The variational second diagonal 9.09 has relative error .01.
        report = {"status": "completed", "gyre": {"w_osc": 10}, "checked_output": {"grid_points": 2},
                  "gate": {"n_pg": [-1, 0], "omega_code": [2., 3.],
                           "functional": [[4., .06], [.06, 9.]],
                           "variational": [[4., 0.], [0., 9.09]],
                           "functional_error": [0., 0.], "variational_error": [0., .01],
                           "offdiagonal_error": [.01, .01], "passed": [True, False], "all_passed": False,
                           "thresholds": {"functional": .02, "variational": .005}}}
        summary, rows = diag.summarize_gate(report)
        self.assertEqual(summary["passed_modes"], 1)
        self.assertAlmostEqual(summary["max_offdiagonal_percent"], 1.)
        self.assertAlmostEqual(rows[1]["variational_percent"], 1.)
        bad = deepcopy(report)
        bad["gate"]["functional"][0][0] = 4.1
        with self.assertRaisesRegex(ValueError, "matrix/diagnostic mismatch"):
            diag.summarize_gate(bad)
        bad = deepcopy(report)
        bad["gate"]["passed"] = [True, True]
        with self.assertRaisesRegex(ValueError, "pass mask"):
            diag.summarize_gate(bad)

    def test_observer_identity_is_energy_change_over_dt(self):
        event = {"event": 1, "dt_seconds": 2., "max_zone": 5,
                 "max_equation": "dlnE_dt", "max_weighted_residual": .3,
                 "cells": {5: {"values": {"energy": 14., "energy_start": 10., "dedt": 2.,
                                          "eps_grav_form": 0., "energy_residual_from_error": 3., "energy_equation_scale": .1},
                                "hydro": {"dlnE_dt": {"weighted_residual": .3, "residual": .3}}}}}
        result = diag.validate_observer([event])
        self.assertEqual(result["cells_checked"], 1)
        bad = deepcopy(event)
        bad["cells"][5]["values"]["dedt"] = 3.
        with self.assertRaisesRegex(ValueError, "dedt identity mismatch"):
            diag.validate_observer([bad])

    def test_required_evidence_missing_corrupt_and_relocated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = "archive/01_resolution/reports/required.json"
            report = root / relative
            report.parent.mkdir(parents=True)
            report.write_text('{"status": "completed"}')
            manifest = {"schema": "mesa-diagnostics-archive/1", "file_count": 1,
                        "origins": [{"original_root": "/historical/pilot", "relative_root": "archive/01_resolution"}],
                        "files": {relative: {"bytes": report.stat().st_size, "sha256": diag.digest(report)}}}
            (root / "archive-manifest.json").write_text(json.dumps(manifest))
            evidence = diag.Evidence(root)
            self.assertEqual(evidence.resolve("/historical/pilot/reports/required.json"), report)
            self.assertEqual(evidence.json("01_resolution/reports/required.json")["status"], "completed")
            report.write_text('{"status": "corrupted"}')
            with self.assertRaisesRegex(ValueError, "differs"):
                diag.Evidence(root).json("01_resolution/reports/required.json")
            report.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Required evidence is missing"):
                diag.Evidence(root).json("01_resolution/reports/required.json")

    def test_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "summary.json"
            diag.write_summary(output, {"schema": "test", "Xc": .34})
            self.assertEqual(json.loads(output.read_text())["Xc"], .34)
            with self.assertRaises(FileExistsError):
                diag.write_summary(output, {"replacement": True})


if __name__ == "__main__":
    unittest.main()

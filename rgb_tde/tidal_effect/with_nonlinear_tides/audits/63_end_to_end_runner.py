"""Reproduce a clean archived derivative without using copied result files."""
from pathlib import Path
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"
AUDIT = Path(__file__).resolve().parent
STAGE = Path(tempfile.mkdtemp(prefix="pertde-audit63-"))
ARCHIVE = STAGE / "PerTDE-binary-stage.zip"
EXTRACTED = STAGE / "extracted" / ROOT.name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


source_hashes = {}
with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(x in relative.parts for x in ("__pycache__", "audits", "results", ".git")):
            continue
        if path.suffix in (".zip", ".pyc", ".gif") or path.name == "report.html" or path.stem.endswith("_initial"):
            continue
        bundle.write(path, Path(ROOT.name) / relative)
        source_hashes[str(relative)] = sha(path)
with zipfile.ZipFile(ARCHIVE) as bundle:
    bundle.extractall(STAGE / "extracted")

env = dict(os.environ)
env.pop("PYTHONPATH", None)
env["MPLBACKEND"] = "Agg"
commands = []


def run(label, args):
    start = time.monotonic()
    proc = subprocess.run([sys.executable, *args], cwd=EXTRACTED, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = AUDIT / f"63_{label}.log"
    log.write_text(proc.stdout)
    record = {"label": label, "arguments": [sys.executable, *args], "exit_code": proc.returncode,
              "wall_seconds": time.monotonic()-start, "log": log.name}
    commands.append(record)
    print(json.dumps(record), flush=True)
    if proc.returncode:
        raise RuntimeError(f"{label} failed, see {log}")
    return proc.stdout


versions = json.loads(run("versions", ["-c", "import json,sys,importlib.metadata as m; import binary_tides; print(json.dumps({'python':sys.version, 'packages':{x:m.version(x) for x in ['numpy','scipy','matplotlib','pillow']},'hdf_modules_imported':[x for x in sys.modules if x.split('.')[0] in ['h5py','pygyre']], 'module_path':binary_tides.__file__}))"]))
test_output = run("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"])
run("examples", ["run_examples.py", "--case", "all"])
run("figures", ["make_figures.py", "--case", "all"])
run("report", ["make_report.py"])

baseline = json.loads((ROOT / "results" / "summary.json").read_text())
reproduced = json.loads((EXTRACTED / "results" / "summary.json").read_text())
comparison = {}
for case in ("binary", "capture"):
    fields = ["E_orb_initial", "E_orb_final", "E_modes_final", "E_interaction_final", "duration_seconds", "pericenter_radii_rsun", "pericenter_times"]
    if case == "capture":
        fields += ["outgoing_interaction_phase_bound", "endpoint_orbital_energy_upper_bound", "first_pass_capture", "endpoint_phase_robust_binding", "permanent_capture_established"]
    else:
        fields += ["mean_apsidal_advance_degrees", "orbital_energy_always_negative"]
    comparison[case] = {}
    for field in fields:
        reference, actual = baseline[case][field], reproduced[case][field]
        if isinstance(reference, bool):
            passed = actual is reference
            delta = 0.0 if passed else 1.0
        else:
            reference_values = reference if isinstance(reference, list) else [reference]
            actual_values = actual if isinstance(actual, list) else [actual]
            passed = len(reference_values) == len(actual_values) and all(abs(a-r) <= 1e-14+1e-10*abs(r) for r, a in zip(reference_values, actual_values))
            delta = max(abs(a-r) for r, a in zip(reference_values, actual_values))
        comparison[case][field] = {"reference": reference, "reproduced": actual, "max_absolute_difference": delta, "pass": passed}

required = ["binary.npz", "binary.json", "binary_point_mass.npz", "binary_point_mass.json", "capture.npz", "capture.json", "capture_point_mass.npz", "capture_point_mass.json", "summary.json", "binary_overview.png", "binary_overview.pdf", "capture_overview.png", "capture_overview.pdf"]
outputs = {}
for name in required:
    path = EXTRACTED / "results" / name
    outputs[f"results/{name}"] = {"exists": path.is_file(), "bytes": path.stat().st_size if path.exists() else 0, "sha256": sha(path) if path.exists() else None}
path = EXTRACTED / "report.html"
outputs["report.html"] = {"exists": path.is_file(), "bytes": path.stat().st_size, "sha256": sha(path)}
offline_report = path.read_text()
external_dependencies = [s for s in ('<script src="http', '<script src=\'http', '<link href="http', '<link rel="stylesheet" href="http') if s in offline_report]
source_changes = [name for name, digest in source_hashes.items() if name.endswith(".py") and sha(ROOT / name) != digest]
all_passed = ("Ran 22 tests" in test_output and all(c["exit_code"] == 0 for c in commands)
              and all(x["pass"] for values in comparison.values() for x in values.values())
              and all(x["exists"] and x["bytes"] > 0 for x in outputs.values())
              and not versions["hdf_modules_imported"] and not source_changes and not external_dependencies)
report = {"audit": 63, "pass": all_passed, "staging_directory": str(STAGE),
          "archive_path": str(ARCHIVE), "archive_bytes": ARCHIVE.stat().st_size,
          "archive_file_count": len(source_hashes), "versions": versions,
          "platform": platform.platform(), "commands": commands,
          "numerical_comparison_tolerance": {"relative": 1e-10, "absolute": 1e-14},
          "comparisons": comparison, "outputs": outputs, "source_changes_during_reproduction": source_changes,
          "report_external_script_or_stylesheet_dependencies": external_dependencies,
          "network_or_installation_commands": [],
          "limitations": ["One installed Python and dependency environment was tested.", "GIF generation was intentionally not repeated.", "Generated PNG/PDF and HTML presence are checked here, earlier visualization audits inspect rendering.", "The staging archive excludes generated results and audit material, and is not the final delivery archive."]}
(AUDIT / "63_end_to_end.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps({"pass": all_passed, "staging_directory": str(STAGE), "report": str(AUDIT / "63_end_to_end.json")}), flush=True)
if not all_passed:
    raise RuntimeError("One or more end-to-end assertions failed")

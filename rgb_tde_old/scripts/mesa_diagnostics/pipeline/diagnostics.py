"""Read the three archived MESA/GYRE campaigns without running simulations.

Inputs: archive-manifest.json, saved reports, inlists, stdout, profiles, and
observer records. Outputs: plain dictionaries and optional exclusively-created
JSON. Python >=3.9, standard library only. External MESA source links are optional provenance only; all required evidence
lives under the configurable data root.

Example (from repository root)::

    python scripts/mesa_diagnostics/pipeline/diagnostics.py --full-hash-check

All values retain cgs units unless named otherwise. Gate errors are fractions;
table fields ending in _percent multiply those fractions by 100.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import shlex

REPORTS = (
    "01_resolution/reports/coarse-wosc10.json",
    "01_resolution/reports/coarse-wosc100.json",
    "02_initialization/reports/fine-dt1-wosc10.json",
    "02_initialization/reports/fine-dt1-wosc100.json",
)
LABEL = "MAMS0p4Msun"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read required JSON evidence {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


class Evidence:
    """One archive and its explicit relocation map; cache hashes, never results.

    Every archived file read by the diagnosis is checked against the manifest.
    Full validation additionally hashes unused binaries and historical products.
    The coarse reference bundle carries its own manifest. No search for
    replacement datasets occurs. External source files are optional links.
    """
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self.manifest = read_json(self.root / "archive-manifest.json")
        if self.manifest.get("schema") != "mesa-diagnostics-archive/1":
            raise ValueError("Unsupported or missing archive manifest schema")
        if self.manifest["file_count"] != len(self.manifest["files"]):
            raise ValueError("Archive manifest file count is inconsistent")
        self.verified = {}

    def resolve(self, recorded: str) -> Path:
        path = Path(recorded)
        # Archive origins take precedence: never fall back to a stale old tree.
        for origin in self.manifest["origins"]:
            try:
                return self.root / origin["relative_root"] / path.relative_to(origin["original_root"])
            except ValueError:
                pass
        return path if path.is_absolute() else self.root / path

    def verify(self, path: Path, expected: str | None = None) -> Path:
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required evidence is missing: {path}; restore this exact evidence, do not substitute another dataset")
        try:
            relative = str(path.relative_to(self.root))
        except ValueError:
            relative = None
        entry = self.manifest["files"].get(relative)
        if relative and relative.startswith("archive/") and entry is None:
            raise ValueError(f"Evidence is not recorded in archive manifest: {path}")
        if entry and path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Evidence byte count differs: {path}")
        actual = self.verified.setdefault(str(path), None)
        if actual is None:
            actual = self.verified[str(path)] = digest(path)
        if entry and actual != entry["sha256"] or expected and actual != expected:
            raise ValueError(f"Evidence SHA256 differs: {path}")
        return path

    def file(self, relative: str) -> Path:
        return self.verify(self.root / "archive" / relative)

    def json(self, relative: str) -> dict:
        return read_json(self.file(relative))

    def full_hash_check(self) -> dict:
        for relative in self.manifest["files"]:
            self.verify(self.root / relative)
        return {"files": len(self.manifest["files"]), "bytes": sum(v["bytes"] for v in self.manifest["files"].values()), "all_hashes_match": True}


def inlist_values(path: Path) -> dict:
    """Read simple assignments from these saved inlists; retain namelist names."""
    result = {}
    section = None
    for number, original in enumerate(path.read_text().splitlines(), 1):
        line = original.split("!", 1)[0].strip()
        if line.startswith("&"):
            section = line[1:].lower()
        elif line.startswith("/"):
            section = None
        elif section and "=" in line:
            key, value = map(str.strip, line.split("=", 1))
            value = value.rstrip(",")
            if value.lower() in (".true.", ".false."):
                parsed = value.lower() == ".true."
            elif value.startswith(("'", '"')):
                parsed = value.strip("'\"")
            else:
                try:
                    parsed = float(value.replace("d", "e").replace("D", "E"))
                except ValueError:
                    parsed = value
            result[f"{section}.{key.lower()}"] = {"value": parsed, "line": number}
    if not result:
        raise ValueError(f"No inlist assignments in {path}")
    return result


def profile_header(path: Path) -> dict:
    with path.open() as stream:
        rows = [shlex.split(next(stream)) for _ in range(3)]
    if len(rows[1]) != len(rows[2]):
        raise ValueError(f"Malformed MESA profile header: {path}")
    return dict(zip(rows[1], rows[2]))


def verify_paired_eos(model: Path, eos: Path) -> int:
    """Check same-model radius, density and Gamma1; tolerance covers text rounding.

    GYRE rows are [index,r,m,L,P,T,rho,...,Gamma1,...], EOS rows
    [index,r,rho,Gamma1,...]. This is an identity check, not EOS accuracy.
    """
    a_lines, b_lines = model.read_text().splitlines(), eos.read_text().splitlines()
    a_head = [float(v) for v in a_lines[0].split()]
    b_head = [float(v) for v in b_lines[0].removeprefix("# n M R L: ").split()]
    if len(a_head) != 5 or len(b_head) != 4 or a_head[0] != b_head[0]:
        raise ValueError("MESA pulse/EOS headers do not agree")
    count = int(a_head[0])
    if count < 2 or count != a_head[0]:
        raise ValueError("Invalid MESA pulse point count")
    for a, b in zip(a_head[1:4], b_head[1:4]):
        if not math.isfinite(a) or not math.isclose(a, b, rel_tol=2e-12):
            raise ValueError("MESA pulse/EOS mass, radius, or luminosity differ")
    a_rows = [[float(v) for v in line.split()] for line in a_lines[1:] if line.strip()]
    b_rows = [[float(v) for v in line.split()] for line in b_lines[2:] if line.strip()]
    if len(a_rows) != count or len(b_rows) != count:
        raise ValueError("Incomplete MESA pulse/EOS data")
    for i, (a, b) in enumerate(zip(a_rows, b_rows), 1):
        if len(a) < 10 or len(b) != 12 or a[0] != i or b[0] != i:
            raise ValueError(f"Malformed MESA pulse/EOS row {i}")
        if not all(math.isfinite(v) for v in a + b):
            raise ValueError(f"Nonfinite MESA pulse/EOS row {i}")
        if not all(math.isclose(a[j], b[k], rel_tol=2e-12) for j, k in ((1, 1), (6, 2), (9, 3))):
            raise ValueError(f"MESA pulse/EOS pairing differs at row {i}")
    return count


# Adapted from the archived observer_analysis.py and startup_diagnostics.py.
# Kept local so saved-data diagnosis does not import old absolute-path launchers.
def read_observer(path: Path) -> list[dict]:
    """Read complete observer events without changing their normalization."""
    events = []
    current = None
    with path.open() as stream:
        for lineno, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            kind = fields[0]
            if kind == "META":
                if len(fields) != 13:
                    raise ValueError(f"Malformed META at {path}:{lineno}")
                keys = ("event", "model_number", "solver_call", "solver_iter", "retry_count",
                        "nz", "nvar", "max_equation_index", "max_zone")
                current = dict(zip(keys, map(int, fields[1:10])))
                current.update(dt_seconds=float(fields[10]), max_weighted_residual=float(fields[11]),
                               max_equation=fields[12], cells={})
                if current["event"] != len(events) + 1:
                    raise ValueError(f"Nonsequential observer event at {path}:{lineno}")
                events.append(current)
                continue
            if current is None or int(fields[1]) != current["event"]:
                raise ValueError(f"Missing/mismatched event at {path}:{lineno}")
            zone = int(fields[2])
            cell = current["cells"].setdefault(zone, {"values": {}, "hydro": {}, "gradT_partials": {}})
            if kind == "VALUE" and len(fields) == 5:
                cell["values"][fields[3]] = float(fields[4])
            elif kind == "HYDRO" and len(fields) == 8:
                cell["hydro"][fields[4]] = dict(equation_index=int(fields[3]), residual=float(fields[5]),
                                              weight=float(fields[6]), weighted_residual=float(fields[7]))
            elif kind == "GRADT_PARTIAL" and len(fields) == 5:
                cell["gradT_partials"][int(fields[3])] = float(fields[4])
            else:
                raise ValueError(f"Malformed {kind} at {path}:{lineno}")
    return events


def validate_observer(events: list[dict]) -> dict:
    """Check local maxima and stored energy-term identities independently.

    3e-15 relative tolerance covers decimal round trips and the few ordinary
    floating-point operations repeated here. The small absolute floor handles
    exactly zero and subnormal results. These are identity checks, not a
    tolerance on the stellar solution. MESA's accurate energy summation can
    differ from an ordinary sum, so that sum is reported rather than asserted.
    """
    max_weighted_error = 0.0
    max_dedt_relative_error = 0.0
    max_energy_residual_relative_error = 0.0
    cells_checked = 0
    for event in events:
        cell = event["cells"].get(event["max_zone"])
        if cell is None:
            raise ValueError(f"Missing maximum cell in event {event['event']}")
        if event["max_equation"] in cell["hydro"]:
            expected = abs(cell["hydro"][event["max_equation"]]["weighted_residual"])
            if not math.isclose(event["max_weighted_residual"], expected, rel_tol=3e-15, abs_tol=1e-300):
                raise ValueError(f"Maximum residual mismatch in event {event['event']}")
            max_weighted_error = max(max_weighted_error, abs(event["max_weighted_residual"]-expected))
        for cell in event["cells"].values():
            values = cell["values"]
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Nonfinite observer state in event {event['event']}")
            cells_checked += 1
            if values.get("eps_grav_form") == 0:
                expected = (values["energy"] - values["energy_start"])/event["dt_seconds"]
                actual = values["dedt"]
                if not math.isclose(actual, expected, rel_tol=3e-15, abs_tol=1e-300):
                    raise ValueError(f"dedt identity mismatch in event {event['event']}")
                max_dedt_relative_error = max(max_dedt_relative_error,
                    abs(actual-expected)/max(abs(actual),abs(expected),1e-300))
            if "dlnE_dt" in cell["hydro"]:
                expected = values["energy_residual_from_error"]*values["energy_equation_scale"]
                actual = cell["hydro"]["dlnE_dt"]["residual"]
                if not math.isclose(actual, expected, rel_tol=3e-15, abs_tol=1e-300):
                    raise ValueError(f"Normalized energy residual mismatch in event {event['event']}")
                max_energy_residual_relative_error = max(max_energy_residual_relative_error,
                    abs(actual-expected)/max(abs(actual),abs(expected),1e-300))
    return {"events": len(events), "cells_checked": cells_checked,
            "max_weighted_residual_absolute_error": max_weighted_error,
            "max_dedt_identity_relative_error": max_dedt_relative_error,
            "max_energy_residual_identity_relative_error": max_energy_residual_relative_error}


def maximum_cell_record(event: dict) -> dict:
    record = {key: value for key, value in event.items() if key != "cells"}
    record.update(event["cells"][event["max_zone"]]["values"])
    record["hydro"] = event["cells"][event["max_zone"]]["hydro"]
    return record



def parse_solver_trace(text: str) -> dict:
    """Separate normal evolution from PMS using the post-relaxation stop marker.

    Rows retain equation names and MESA zone indices (surface is zone 1).
    A row is a nonlinear-solver report, not necessarily an accepted model.
    Printed residuals are MESA's internally normalized residuals.
    """
    marker = re.search(r"(?m)^\s*steps_to_take_before_terminate\s+3\s*$", text)
    normal = text[marker.end():] if marker else ""
    number = r"[-+0-9.EeDd]+"
    pattern = re.compile(
        rf"^\s*(\d+)\s+(\d+)\s+coeff\s+({number})\s+avg resid\s+({number})"
        rf"\s+max resid\s+(\S+)\s+(\d+)\s*({number})\s+mix type\s+(\S+)"
        rf"\s+avg corr\s+({number})\s+max corr\s+(\S+)\s+(\d+)\s*({number})"
        rf"\s+mix type\s+(\S+)\s*(.*)$", re.MULTILINE)
    def real(value: str) -> float:
        return float(value.replace("D", "E").replace("d", "e"))
    rows = []
    for match in pattern.finditer(normal):
        model, iteration, coeff, avg, equation, zone, maximum, mix, corr_avg, variable, corr_zone, corr_max, corr_mix, message = match.groups()
        rows.append({"model_number": int(model), "iteration": int(iteration), "coefficient": real(coeff),
                     "residual_norm": real(avg), "max_residual_equation": equation,
                     "max_residual_zone": int(zone), "max_residual": real(maximum), "mix_types": mix,
                     "correction_norm": real(corr_avg), "max_correction_variable": variable,
                     "max_correction_zone": int(corr_zone), "max_correction": real(corr_max),
                     "correction_mix_types": corr_mix, "message": message.strip()})
    return {"normal_evolution_marker_found": marker is not None, "solver_rows": rows,
            "max_residual_equation_counts": dict(Counter(row["max_residual_equation"] for row in rows)),
            "normal_retry_lines": re.findall(r"(?m)^\s*retry:.*$", normal),
            "termination_codes": re.findall(r"(?m)^termination code:\s*(.+)$", text)}


def summarize_gate(report: dict) -> tuple[dict, list[dict]]:
    r"""Recompute recorded gate diagnostics from saved matrices, not a new GYRE run.

    E_F,i=K_ii/omega_i^2-1; E_V,i=Kv_ii/omega_i^2-1;
    E_off,i=max(j!=i)|K_ij/(omega_i omega_j)|. The historical gate
    requires |E_F| and E_off <= functional threshold and |E_V| <=
    variational threshold. Matrices and frequencies use the report's common
    dimensionless code normalization. Decimal identity tolerance is 3e-14.
    """
    if report.get("status") != "completed":
        raise ValueError("Required GYRE report is not completed")
    gate = report["gate"]
    modes, omega = gate["n_pg"], gate["omega_code"]
    n = len(modes)
    if n == 0 or len(set(modes)) != n:
        raise ValueError("Missing or duplicate GYRE modes")
    for key in ("omega_code", "functional_error", "variational_error", "offdiagonal_error", "passed"):
        if len(gate[key]) != n:
            raise ValueError(f"Incorrect gate array length: {key}")
    for key in ("functional", "variational"):
        if len(gate[key]) != n or any(len(row) != n for row in gate[key]):
            raise ValueError(f"Incorrect gate matrix shape: {key}")
        if not all(math.isfinite(v) for row in gate[key] for v in row):
            raise ValueError(f"Nonfinite gate matrix: {key}")
    if any(not math.isfinite(w) or w <= 0 for w in omega):
        raise ValueError("GYRE frequencies must be positive and finite")
    ft, vt = gate["thresholds"]["functional"], gate["thresholds"]["variational"]
    if not all(math.isfinite(t) and t > 0 for t in (ft, vt)):
        raise ValueError("Invalid saved gate threshold")
    rows = []
    for i, mode in enumerate(modes):
        ef = gate["functional"][i][i] / omega[i]**2 - 1
        ev = gate["variational"][i][i] / omega[i]**2 - 1
        off = max((abs(gate["functional"][i][j] / (omega[i]*omega[j])) for j in range(n) if i != j), default=0.0)
        for key, actual in (("functional_error", ef), ("variational_error", ev), ("offdiagonal_error", off)):
            if not math.isclose(actual, gate[key][i], rel_tol=3e-14, abs_tol=3e-14):
                raise ValueError(f"Saved gate matrix/diagnostic mismatch: {key}, n_pg={mode}")
        passed = abs(ef) <= ft and abs(ev) <= vt and off <= ft
        if passed != gate["passed"][i]:
            raise ValueError(f"Saved gate pass mask differs at n_pg={mode}")
        rows.append({"n_pg": mode, "functional_percent": 100*ef, "variational_percent": 100*ev,
                     "offdiagonal_percent": 100*off, "passed": passed})
    if all(row["passed"] for row in rows) != gate["all_passed"]:
        raise ValueError("Saved all_passed flag differs from per-mode decisions")
    result = {"w_osc": report["gyre"]["w_osc"], "grid_points": report["checked_output"]["grid_points"],
              "mode_count": n, "n_pg_min": min(modes), "n_pg_max": max(modes),
              "functional_gate_percent": ft*100, "variational_gate_percent": vt*100,
              "passed_modes": sum(row["passed"] for row in rows), "all_passed": gate["all_passed"]}
    for field in ("functional", "variational", "offdiagonal"):
        worst = max(rows, key=lambda row: abs(row[field+"_percent"]))
        result["max_"+field+"_percent"] = abs(worst[field+"_percent"])
        result["worst_"+field+"_n_pg"] = worst["n_pg"]
    return result, rows


def analyze_gyre(evidence: Evidence) -> dict:
    summaries, modes, paths = [], {}, []
    for relative in REPORTS:
        report = evidence.json(relative)
        summary, rows = summarize_gate(report)
        name = Path(relative).stem
        summary = {"case": name, **summary, "completed_utc": report["completed_utc"],
                   "report": str(evidence.file(relative))}
        summaries.append(summary)
        modes[name] = rows
        if name.startswith("fine-"):
            # Verify the actual used model and EOS, not merely a similar endpoint.
            model = evidence.verify(evidence.resolve(report["model"]["work_copy"]), report["model"]["work_copy_sha256"])
            source = evidence.verify(evidence.resolve(report["model"]["copied_source"]), report["model"]["work_copy_sha256"])
            eos = evidence.verify(evidence.resolve(report["eos"]["file"]), report["eos"]["sha256"])
            checked = report["checked_output"]
            gyre_summary = evidence.verify(evidence.resolve(checked["summary"]), checked["summary_sha256"])
            paths.append({"case": name, "model": str(source), "paired_EOS": str(eos),
                          "GYRE_directory": str(gyre_summary.parent), "GYRE_model_copy": str(model),
                          "approval": "NOT approved for energy-gated production"})
    return {"summary": summaries, "modes": modes, "selected_model_paths": paths,
            "gate_identity_checks": "Saved matrices reproduce per-mode errors and all acceptance masks"}


def normal_evolution(text: str) -> str:
    marker = "finished doing relax_to_radiative_core"
    if marker not in text:
        raise ValueError("MESA stdout lacks the normal-evolution boundary after PMS relaxation")
    return text.split(marker, 1)[1]


def analyze_initialization(evidence: Evidence) -> dict:
    endpoints, configurations, changes, chronology = [], {}, {}, []
    for name in ("dt-1yr", "dt-10yr"):
        base = f"02_initialization/cases/{name}/{LABEL}"
        record = evidence.json(base + "/completed.json")
        if record.get("status") != "completed_verified":
            raise ValueError(f"Initialization completion not verified: {name}")
        for relative, checksum in record["files_sha256"].items():
            evidence.verify(evidence.file(base + "/" + relative), checksum)
        inlist = evidence.file(base + "/inlist_project")
        controls = inlist_values(inlist)
        setup = evidence.json(base + "/initialization-setup.json")
        evidence.verify(inlist, setup["case_sha256"]["inlist_project"])
        text = evidence.file(base + "/mesa.out").read_text()
        normal = normal_evolution(text)
        codes = re.findall(r"(?m)^termination code:\s*(.+)$", text)
        if codes != ["xa_central_lower_limit"] or record["termination_line"] != "termination code: xa_central_lower_limit":
            raise ValueError(f"Not a physical MAMS completion: {name}")
        observed = re.findall(r"set_initial_dt \(years\)\s+([^\s]+)", normal)
        if len(observed) != 1:
            raise ValueError(f"Expected one observed initial timestep: {name}")
        years = float(observed[0].replace("D", "E"))
        if years != record["observed_initial_dt_years"] or years != controls["star_job.years_for_initial_dt"]["value"]:
            raise ValueError(f"Initial timestep in stdout/record/inlist differs: {name}")
        header = profile_header(evidence.file(base + f"/{LABEL}.profile"))
        for key in ("center_h1", "photosphere_r", "star_age", "model_number", "num_zones"):
            if float(header[key]) != float(record["profile_header"][key]):
                raise ValueError(f"Profile/completion mismatch for {name}: {key}")
        target = controls["controls.xa_central_lower_limit(1)"]["value"]
        if not 0 <= float(header["center_h1"]) < target:
            raise ValueError(f"Endpoint does not cross its central-H threshold: {name}")
        paired = verify_paired_eos(evidence.file(base + f"/{LABEL}.mesa"), evidence.file(base + "/pulse_extras.dat"))
        if paired != record["paired_pulse_points"]:
            raise ValueError(f"Completion pulse point count differs: {name}")
        endpoints.append({"case": name, "Xc": float(header["center_h1"]), "radius_Rsun": float(header["photosphere_r"]),
                          "age_years": float(header["star_age"]), "model_number": int(header["model_number"]),
                          "zones": int(header["num_zones"]), "paired_pulse_points": paired,
                          "observed_initial_dt_years": years,
                          "normal_retries": len(re.findall(r"(?m)^\s*retry:", normal)), "termination": codes[0],
                          "profile": str(evidence.file(base + f"/{LABEL}.profile"))})
        configurations[name] = {"path": str(inlist), "assignments": controls}
        changes[name] = evidence.file(base + "/inlist.diff").read_text()
        chronology.append({"UTC": record["completed_utc"], "attempt": "Full fine PMS " + name,
                           "terminal_outcome": codes[0], "meaning": "Physical MAMS threshold crossed",
                           "source": str(evidence.file(base + "/completed.json"))})
    a, b = endpoints
    sensitivity = {"abs_delta_Xc": abs(a["Xc"]-b["Xc"]),
                   "symmetric_relative_radius_difference": 2*abs(a["radius_Rsun"]-b["radius_Rsun"])/(a["radius_Rsun"]+b["radius_Rsun"])}
    return {"endpoints": endpoints, "configurations": configurations, "inlist_changes": changes,
            "sensitivity": sensitivity, "chronology": chronology}


def analyze_startup(evidence: Evidence) -> dict:
    """Verify exact-photo interventions and small numerical identities from raw data."""
    saved = evidence.json("03_startup/startup-diagnosis-evidence.json")
    if saved.get("schema") != "mesa-startup-causal-diagnosis/1":
        raise ValueError("Unexpected startup diagnosis schema")
    rows, traces, events, photos, chronology = [], {}, {}, [], []
    for name in ("original", "observer", "observer-no-remesh", "observer-force-1yr"):
        base = "03_startup/restarts/" + name
        record = evidence.json(base + "/restart-completed.json")
        setup = evidence.json(base + "/restart-setup.json")
        for relative, checksum in record["files_sha256"].items():
            evidence.verify(evidence.file(base + "/" + relative), checksum)
        photo = evidence.file(base + "/restart_photo")
        evidence.verify(photo, setup["case_sha256"]["restart_photo"])
        photos.append(digest(photo))
        traces[name] = parse_solver_trace(evidence.file(base + "/mesa.out").read_text())
        trace = traces[name]
        if not trace["normal_evolution_marker_found"] or not trace["solver_rows"]:
            raise ValueError(f"Missing bounded solver trace: {name}")
        accepted = sorted({r["model_number"] for r in trace["solver_rows"] if r["message"] == "okay!"})
        row = {"case": name, "termination": ", ".join(trace["termination_codes"]),
               "accepted_models": accepted, "normal_retries": len(trace["normal_retry_lines"]),
               "remesh": setup["okay_to_remesh"], "forced_dt_years": setup["force_timestep_years"],
               "physical_MAMS_completion": False}
        if setup["observer"]:
            events[name] = read_observer(evidence.file(base + "/matrix_observer.data"))
            row.update(validate_observer(events[name]))
            row["first_trial_dt_seconds"] = events[name][0]["dt_seconds"]
            row["first_mesh_zones"] = events[name][0]["nz"]
        historical = saved["matched_photo_cases"][name]
        if trace["termination_codes"] != historical["termination_codes"] or accepted != historical["accepted_models"]:
            raise ValueError(f"Raw startup outcome differs from saved diagnosis: {name}")
        rows.append(row)
        chronology.append({"UTC": record["completed_utc"], "attempt": "Same-photo " + name,
                           "terminal_outcome": row["termination"], "meaning": "Bounded diagnostic; not a MAMS endpoint",
                           "source": str(evidence.file(base + "/restart-completed.json"))})
    original = evidence.file("03_startup/restarts/original/mesa.out").read_bytes()
    observer = evidence.file("03_startup/restarts/observer/mesa.out").read_bytes()
    pms = parse_solver_trace(evidence.file(f"03_startup/cases/dt-default/{LABEL}/mesa.out").read_text())
    model2 = [r for r in pms["solver_rows"] if r["model_number"] == 2]
    if original != observer or model2 != traces["original"]["solver_rows"] or len(set(photos)) != 1:
        raise ValueError("Matched-photo/nonperturbative replay verification failed")
    failed = events["observer"]
    first, newton = maximum_cell_record(failed[0]), maximum_cell_record(failed[1])
    force_first = maximum_cell_record(events["observer-force-1yr"][0])
    state_keys = ("q", "m_grams", "dm_grams", "r_cm", "T_K", "rho", "Peos", "L_outer", "energy", "energy_start", "gradT", "gradr")
    same_state = all(first[k] == force_first[k] for k in state_keys)
    if not same_state:
        raise ValueError("Forced-year control differs in remeshed pre-Newton state")
    for key in ("energy_minus_start", "energy_start", "energy_spacing", "L_outer", "gradT", "gradr", "max_weighted_residual"):
        if newton[key] != saved["quantitative_evidence"]["failing_trial"][key]:
            raise ValueError(f"Raw first-Newton value differs from saved diagnosis: {key}")
    trial_rows = []
    for index, label in ((0, "Before Newton, remeshed"), (1, "First Newton trial"), (4, "Oscillating trial"), (5, "Oscillating trial")):
        r = maximum_cell_record(failed[index])
        trial_rows.append({"state": label, "event": r["event"], "iteration": r["solver_iter"], "zone": r["max_zone"],
                           "r_over_R": r["r_div_surface_r"], "L_erg_per_s": r["L_outer"], "gradr": r["gradr"],
                           "gradT": r["gradT"], "equation": r["max_equation"], "weighted_residual": r["max_weighted_residual"]})
    numerical = {"same_photo_sha256": photos[0], "stdout_byte_identical": True, "matching_model2_solver_rows": len(model2),
                 "same_remeshed_structure_at_1yr": same_state,
                 "pre_remesh_zones": events["observer-no-remesh"][0]["nz"], "post_remesh_zones": first["nz"],
                 "trial_dt_seconds": first["dt_seconds"], "pre_Newton_HSE_residual": first["hydro"]["dv_dt"]["residual"],
                 "pre_Newton_temperature_residual": first["hydro"]["equL"]["residual"],
                 "delta_e_erg_per_g": newton["energy_minus_start"], "e_start_erg_per_g": newton["energy_start"],
                 "energy_spacing_erg_per_g": newton["energy_spacing"],
                 "delta_e_over_e": newton["energy_minus_start"]/newton["energy_start"],
                 "delta_e_in_float_spacings": newton["energy_minus_start"]/newton["energy_spacing"],
                 "dedt_erg_per_g_per_s": newton["dedt"],
                 "no_remesh_initial_max_residual": events["observer-no-remesh"][0]["max_weighted_residual"]}
    sources = []
    for source in saved["source_references"]:
        path = evidence.resolve(source["path"])
        exists = path.is_file()
        sources.append({"claim": source["claim"], "source": str(path), "line": source["line"],
                        "available": exists, "saved_sha256": source["sha256"],
                        "matches_saved_source": digest(path) == source["sha256"] if exists else None})
    return {"cases": rows, "trial_states": trial_rows, "numerical_checks": numerical,
            "source_references": sources, "interpretation_limits": saved["interpretation_limits"], "chronology": chronology}


def analyze_resolution(evidence: Evidence) -> dict:
    transfer = evidence.json("01_resolution/transfer-record.json")
    status = evidence.json("02_initialization/experiment-status.json")
    previous = status["previous_attempt"]
    text = evidence.file(f"01_resolution/mesa/mesh-0p5/{LABEL}/mesa.out").read_text()
    codes = re.findall(r"(?m)^termination code:\s*(.+)$", text)
    if codes != [previous["termination"]]:
        raise ValueError("Resolution terminal record differs from raw stdout")
    evidence.verify(evidence.file(f"01_resolution/mesa/mesh-0p5/{LABEL}/mesa.out"), previous["stdout_sha256"])
    evidence.verify(evidence.file(f"01_resolution/archived-local/mesa/mesh-0p5/{LABEL}/mesa.out"), transfer["archived_mesa_stdout_sha256"])
    return {"local_interruption": transfer["local_jobs_stopped"], "terminal_attempt": previous,
            "historical_snapshot": str(evidence.file("01_resolution/submissions.json")),
            "chronology": [
                {"UTC": transfer["recorded_utc"], "attempt": "Local fine PMS pilot", "terminal_outcome": "Interrupted: " + transfer["local_jobs_stopped"]["signal"],
                 "meaning": transfer["local_jobs_stopped"]["reason"], "source": str(evidence.file("01_resolution/transfer-record.json"))},
                {"UTC": status["recorded_utc"], "attempt": "Cluster fine PMS, default startup dt", "terminal_outcome": codes[0],
                 "meaning": "Failed; dependent GYRE jobs canceled: " + ", ".join(previous["dependent_gyre_jobs_cancelled"]),
                 "source": str(evidence.file("02_initialization/experiment-status.json"))}]}


def write_summary(path: Path, summary: dict) -> None:
    """Create a new JSON output; refuse to overwrite an existing result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


def markdown_table(rows: list[dict], columns: list[str] | None = None) -> str:
    """Small notebook tables without a dataframe dependency."""
    if not rows:
        return "No rows."
    columns = columns or list(rows[0])
    def format_value(value):
        if isinstance(value, float):
            return f"{value:.10g}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(format_value(row.get(k, "")) for k in columns) + " |" for row in rows]
    return "\n".join(lines)
def analyze_coarse_reference(evidence: Evidence) -> dict:
    manifest = read_json(evidence.root / "reference-manifest.json")
    if manifest.get("schema") != "mesa-diagnostics-references/1":
        raise ValueError("Unsupported coarse reference manifest schema")
    paths = {}
    for relative, entry in manifest["files"].items():
        path = evidence.verify(evidence.root / relative, entry["sha256"])
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Coarse reference byte count differs: {path}")
        paths[path.name] = path
    coarse_report = evidence.json(REPORTS[0])
    evidence.verify(paths[f"{LABEL}.mesa"], coarse_report["model"]["work_copy_sha256"])
    evidence.verify(paths["pulse_extras.dat"], coarse_report["eos"]["sha256"])
    points = verify_paired_eos(paths[f"{LABEL}.mesa"], paths["pulse_extras.dat"])
    header = profile_header(paths[f"{LABEL}.profile"])
    text = paths["mesa.out"].read_text()
    codes = re.findall(r"(?m)^termination code:\s*(.+)$", text)
    if codes != ["xa_central_lower_limit"]:
        raise ValueError("Coarse reference stdout lacks physical central-H completion")
    return {"endpoint": {"case": "coarse", "Xc": float(header["center_h1"]), "radius_Rsun": float(header["photosphere_r"]),
                         "age_years": float(header["star_age"]), "model_number": int(header["model_number"]),
                         "zones": int(header["num_zones"]), "paired_pulse_points": points,
                         "termination": codes[0], "profile": str(paths[f"{LABEL}.profile"])},
            "configuration": {"path": str(paths["inlist_project"]), "assignments": inlist_values(paths["inlist_project"])},
            "provenance": manifest}


def model_settings(coarse: dict, initialization: dict) -> list[dict]:
    """Compare all parsed controls; expose physics separately from numerics."""
    configs = {"coarse": coarse["configuration"], **initialization["configurations"]}
    baseline = configs["coarse"]["assignments"]
    allowed = {"controls.mesh_delta_coeff", "star_job.set_initial_dt", "star_job.years_for_initial_dt"}
    for name, config in initialization["configurations"].items():
        assignments = config["assignments"]
        changed = {k for k in set(baseline) | set(assignments)
                   if baseline.get(k, {}).get("value") != assignments.get(k, {}).get("value")}
        if not changed <= allowed:
            raise ValueError(f"Unexpected coarse/fine inlist differences in {name}: {changed - allowed}")
    keys = [
        ("star_job.create_pre_main_sequence_model", "evolution setup"),
        ("controls.initial_mass", "physics; solar masses"),
        ("controls.initial_y", "physics; mass fraction"),
        ("controls.initial_z", "physics; mass fraction"),
        ("star_job.new_net_name", "physics; nuclear network"),
        ("controls.mixing_length_alpha", "physics; MLT"),
        ("controls.mlt_option", "physics; MLT"),
        ("controls.xa_central_lower_limit(1)", "endpoint threshold; H1 fraction"),
        ("controls.mesh_delta_coeff", "numerical spatial resolution"),
        ("star_job.set_initial_dt", "numerical initialization"),
        ("star_job.years_for_initial_dt", "numerical initialization; years"),
        ("controls.min_timestep_limit", "numerical lower limit; seconds"),
    ]
    rows = []
    for key, kind in keys:
        row = {"setting": key, "role": kind}
        for name, config in configs.items():
            item = config["assignments"].get(key)
            row[name] = item["value"] if item else "not set (MESA default)"
        rows.append(row)
    rows.append({"setting": "X_initial = 1 - Y - Z", "role": "derived mass fraction",
                 **{name: 1-config["assignments"]["controls.initial_y"]["value"]-config["assignments"]["controls.initial_z"]["value"] for name, config in configs.items()}})
    return rows


def build_summary(data_root: Path, full_hash_check: bool = False) -> dict:
    """Shared CLI/notebook saved-data analysis. Never launch MESA, GYRE, or Slurm."""
    evidence = Evidence(data_root)
    scheduler = read_json(evidence.root / "scheduler-snapshot.json")
    if scheduler.get("schema") != "mesa-diagnostics-scheduler-snapshot/1":
        raise ValueError("Unexpected scheduler snapshot schema")
    full_validation = evidence.full_hash_check() if full_hash_check else None
    resolution = analyze_resolution(evidence)
    initialization = analyze_initialization(evidence)
    coarse = analyze_coarse_reference(evidence)
    startup = analyze_startup(evidence)
    gyre = analyze_gyre(evidence)
    chronology = resolution["chronology"] + initialization["chronology"] + startup["chronology"]
    for row in gyre["summary"]:
        chronology.append({"UTC": row["completed_utc"], "attempt": row["case"], "terminal_outcome": "GYRE + matching report completed",
                           "meaning": "Energy gate " + ("PASS" if row["all_passed"] else "FAIL"), "source": row["report"]})
    for name in ("dt-default", "dt-1yr"):
        relative = f"03_startup/cases/{name}/{LABEL}/trace-completed.json"
        record = evidence.json(relative)
        chronology.append({"UTC": record["completed_utc"], "attempt": "Bounded full-PMS startup " + name,
                           "terminal_outcome": ", ".join(record["summary"]["termination_codes"]),
                           "meaning": "Diagnostic trace; not a MAMS endpoint", "source": str(evidence.file(relative))})
    chronology.sort(key=lambda row: row["UTC"].replace(" ", "T", 1))
    versions = {"python": platform.python_version()}
    for package in ("nbformat", "nbclient", "IPython"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed; required only for notebook"
    return {"schema": "mesa-diagnostics-summary/1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "parameters": {"data_root": str(evidence.root), "full_hash_check": full_hash_check}, "software": versions,
            "provenance": {"archive_manifest_sha256": digest(evidence.root / "archive-manifest.json"),
                           "reference_manifest_sha256": digest(evidence.root / "reference-manifest.json"),
                           "scheduler_snapshot_sha256": digest(evidence.root / "scheduler-snapshot.json"),
                           "full_archive_check": full_validation, "verified_input_files": len(evidence.verified),
                           "input_sha256": evidence.verified},
            "campaigns": [
                {"folder": "archive/01_resolution", "question": "Does a finer stellar mesh or denser GYRE grid improve the quadratic-energy gate?", "current_status": "Default fine PMS failed startup; coarse GYRE comparisons complete"},
                {"folder": "archive/02_initialization", "question": "Can explicit initial timesteps complete the same fine PMS evolution?", "current_status": "Both physical MAMS endpoints complete; follow-up GYRE gates fail"},
                {"folder": "archive/03_startup", "question": "Which rejected nonlinear trial causes the fine-mesh startup failure?", "current_status": "Same-photo bounded interventions isolate remesh/timestep interaction"}],
            "chronology": chronology, "scheduler": scheduler, "settings": model_settings(coarse, initialization), "coarse": coarse,
            "resolution": resolution, "initialization": initialization, "startup": startup, "gyre": gyre}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[3] / "results/mesa_diagnostics"
    parser.add_argument("--data-root", type=Path, default=default_root, help="Contains archive/, references/, and both manifests")
    parser.add_argument("--full-hash-check", action="store_true", help="Hash all archived files as well as required evidence")
    parser.add_argument("--output", type=Path, help="Create a new JSON file; without this, print summary to stdout")
    args = parser.parse_args()
    summary = build_summary(args.data_root, args.full_hash_check)
    if args.output:
        write_summary(args.output, summary)
        print(f"Saved {args.output}; verified {summary['provenance']['verified_input_files']} evidence files")
    else:
        print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

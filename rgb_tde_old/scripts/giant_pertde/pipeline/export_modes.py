"""Make the per-star mode tables that giant_pertde.py reads (data preparation, no physics).

For each giant, write results/gyre_results/red_giant/<case>/modes.csv with one
row per l = 2 mode found by GYRE, and modes.json describing it.

Where the numbers come from (raw GYRE runs in results/gyre_results/red_giant/raw/):
  * which modes, and their frequencies: the same frequency windows as the
    spectrum figures (plot_l2_spectra.py: load_spectra / load_batch_spectra);
  * D_n^2 / N_n = |Q_normalized|^2 / 4, the tidal coupling perTDE needs:
      1M_10R           finest-grid (w_osc = 80) high-order overlaps,
                       full_refinement/1M_10R_l2_peak1_w80/w40_w80_comparison.json
      8M_40R, 5M_40R   GYRE's native Q and E, field `native_strength` of the
                       baseline_report.json / window_report.json of each run.

Run:  python scripts/giant_pertde/pipeline/giant_pertde.py export-modes
"""
from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys

from giant_pertde import MODE_ROOT, MODEL_ROOT, ROOT, mesa_structure, sha256

RAW_CAMPAIGN = MODE_ROOT / "raw" / "campaign_1M10R_8M40R"     # 1M_10R and 8M_40R
RAW_BATCH = MODE_ROOT / "raw" / "batch_5M40R"                 # 5M_40R
REFINED_1M = RAW_CAMPAIGN / "full_refinement" / "1M_10R_l2_peak1_w80" / "w40_w80_comparison.json"
COLUMNS = ("omega", "D2_over_N", "strength_fraction", "n_pg", "gyre_id", "source_run")


def spectrum_loader():
    """The window/ownership logic of scripts/run_gyre/pipeline/plot_l2_spectra.py."""
    path = ROOT / "scripts" / "run_gyre" / "pipeline" / "plot_l2_spectra.py"
    spec = importlib.util.spec_from_file_location("plot_l2_spectra", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text())


def campaign_tables(loader):
    """Mode rows for 1M_10R and 8M_40R (the 2026-11-17 search)."""
    spectra, _ = loader.load_spectra(RAW_CAMPAIGN)
    refined = {}
    for match in read_json(REFINED_1M)["matched"]:
        key = (int(match["right"]["id"]), float(match["right"]["omega"]))
        refined[key] = float(match["high_order_right"]["strength"]) / 4

    reports = {}
    tables = {}
    for spectrum in spectra:
        case = spectrum["case"]
        rows = []
        for row in spectrum["rows"]:
            key = (int(row["native_id"]), float(row["omega"]))
            if case == "1M_10R":
                d2_over_n = refined[key]
            else:
                run = row["source_window"]
                if run not in reports:
                    modes = read_json(RAW_CAMPAIGN / run / "baseline_report.json")["modes"]
                    reports[run] = {(int(m["id"]), float(m["omega"])): m for m in modes}
                d2_over_n = float(reports[run][key]["native_strength"]) / 4
            rows.append([row["omega"], d2_over_n, row["strength_fraction"], row["native_n_pg"],
                         row["native_id"], f"raw/{RAW_CAMPAIGN.name}/{row['source_window']}"])
        method = "high_order_strength/4" if case == "1M_10R" else "native_strength/4"
        tables[case] = (rows, method)
    return tables


def batch_table(loader, case="5M_40R"):
    """Mode rows for 5M_40R (the 2026-11-18 full-band batch)."""
    (spectrum,), _ = loader.load_batch_spectra(RAW_BATCH, [case])
    reports = {}
    rows = []
    for row in spectrum["rows"]:
        window = row["source_window"]
        if window not in reports:
            path = RAW_BATCH / "windows" / case / window / "tasks" / "l2_baseline" / "window_report.json"
            reports[window] = {(int(m["id"]), float(m["omega"])): m for m in read_json(path)["modes"]}
        mode = reports[window][(int(row["native_id"]), float(row["omega"]))]
        rows.append([row["omega"], float(mode["native_strength"]) / 4, row["strength_fraction"],
                     row["native_n_pg"], row["native_id"], f"raw/{RAW_BATCH.name}/windows/{case}/{window}"])
    return {case: (rows, "native_strength/4")}


def write_table(case, rows, method, output):
    """Write <output>/<case>/modes.csv (full float precision) and modes.json."""
    folder = Path(output) / case
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "modes.csv"
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for omega, d2_over_n, fraction, n_pg, gyre_id, source in rows:
            writer.writerow([repr(float(omega)), repr(float(d2_over_n)), repr(float(fraction)),
                             int(n_pg), int(gyre_id), source])

    model = MODEL_ROOT / case / f"{case}.mesa"
    structure = mesa_structure(model)
    omegas = [float(row[0]) for row in rows]
    description = {
        "star": case,
        "n_modes": len(rows),
        "omega_min": min(omegas),
        "omega_max": max(omegas),
        "model": str(model.relative_to(ROOT)),
        "model_sha256": sha256(model),
        "M_star_g": structure["M_star_g"],
        "R_star_cm": structure["R_star_cm"],
        "U_bind_GM2_over_R": structure["U_bind"],
        "columns": {
            "omega": "dimensionless angular frequency sigma/sqrt(G M/R^3)",
            "D2_over_N": "perTDE overlap ratio D_n^2/N_n = |Q_normalized|^2/4 (unit-Y_lm normalization)",
            "strength_fraction": "|Q_normalized|^2 / C_2 (source-grid forcing norm); not tidal energy",
            "n_pg": "GYRE radial order (can repeat in giants)",
            "gyre_id": "GYRE mode id within source_run",
            "source_run": "GYRE run directory, relative to this red_giant/ folder",
        },
        "D2_over_N_method": method,
        "modes_sha256": sha256(table),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exporter": "scripts/giant_pertde/pipeline/giant_pertde.py export-modes",
        "caveat": "Finite frequency band; not a complete or converged mode catalogue.",
    }
    (folder / "modes.json").write_text(json.dumps(description, indent=2) + "\n")
    return table


def export_mode_tables(output=MODE_ROOT):
    loader = spectrum_loader()
    tables = {**campaign_tables(loader), **batch_table(loader)}
    return [write_table(case, rows, method, output) for case, (rows, method) in tables.items()]

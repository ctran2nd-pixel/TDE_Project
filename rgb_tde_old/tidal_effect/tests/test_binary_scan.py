r"""Scans: every outcome is a recorded result, outputs carry their inputs, reissuing resumes.

Four cheap points (f modes only, start at 20 R1, 201 samples) cover the
outcomes: the default encounter captures, the same encounter at 20 km/s
escapes (audit 40), a bound orbit with its pericentre inside contact stops at
contact, and asking for g modes of a fully convective star is an input error.
Three full points reproduce the original code's own scans (audits 40 and 41,
the points not among the trajectory goldens) to the regression tolerance.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides import __version__  # noqa: E402
from bintides.bodies import available_stars  # noqa: E402
from bintides.io import load  # noqa: E402
from bintides.scan import (  # noqa: E402
    STATUSES,
    ScanPoint,
    load_manifest,
    make_grid,
    run_point,
    run_scan,
)
from conftest import LEGACY_STAR_DIR, needs_legacy_stars  # noqa: E402

pytestmark = pytest.mark.skipif(not available_stars(), reason="GYRE star files absent")

CHEAP = ScanPoint(modes="f", start=20.0, samples=201)
POINTS = {
    "captured": CHEAP,
    "escaped": dataclasses.replace(CHEAP, v_inf_kms=20.0),
    "contact": dataclasses.replace(CHEAP, orbit="bound", a=3.0, e=0.5, periods=1.0),
    "error": dataclasses.replace(CHEAP, modes="g"),
}


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    outdir = str(tmp_path_factory.mktemp("scan"))
    first = run_scan(POINTS.values(), outdir, progress=False)
    return outdir, first


def test_every_outcome_is_a_recorded_result(scanned):
    outdir, first = scanned
    assert [r.status for r in first] == list(POINTS)
    rows = {row["id"]: row for row in load_manifest(outdir)}
    for status, point in POINTS.items():
        row = rows[point.id]
        assert row["status"] == status in STATUSES
        assert row["rp"] == point.rp and row["modes"] == point.modes
    captured, escaped = rows[POINTS["captured"].id], rows[POINTS["escaped"].id]
    assert captured["captured"] and captured["E_orb_out_over_Estar"] < 0
    assert captured["period_out_days"] > 0 and 2.9 < captured["closest_approach_over_R1"] < 3
    assert not escaped["captured"] and escaped["E_orb_out_over_Estar"] > 0
    assert escaped["a_out_over_R1"] is None
    assert rows[POINTS["contact"].id]["termination"] == "contact"
    assert "no g modes" in rows[POINTS["error"].id]["message"]


def test_outputs_carry_their_inputs(scanned):
    outdir, _ = scanned
    point = POINTS["captured"]
    traj = load(os.path.join(outdir, point.id))
    assert traj.meta["point"] == dataclasses.asdict(point)
    assert traj.meta["version"] == __version__ and "git" in traj.meta
    assert traj.meta["initial"]["kind"] == "encounter"
    assert not os.path.exists(os.path.join(outdir, POINTS["error"].id + ".npz"))


def test_reissuing_resumes_without_recomputation(scanned):
    outdir, _ = scanned
    before = {row["id"]: row for row in load_manifest(outdir)}
    again = run_scan(POINTS.values(), outdir, progress=False)
    assert [r.point for r in again] == [POINTS["error"]]          # only the error is retried
    after = {row["id"]: row for row in load_manifest(outdir)}
    for status in ("captured", "escaped", "contact"):
        key = POINTS[status].id
        assert after[key] == before[key]


def test_resume_refuses_a_cache_from_another_star_collection(scanned):
    """Same ScanPoint.id is not enough provenance after a source migration."""
    outdir, _ = scanned
    point = POINTS["captured"]
    record_path = os.path.join(outdir, point.id + ".json")
    before_manifest = open(os.path.join(outdir, "manifest.json")).read()
    before_npz = open(os.path.join(outdir, point.id + ".npz"), "rb").read()
    record = json.loads(open(record_path).read())
    for body in record["meta"]["binary"]["bodies"]:
        body["star_dir"] = "/legacy/other-gyre"
    record_path_text = json.dumps(record, indent=2) + "\n"
    open(record_path, "w").write(record_path_text)

    with pytest.raises(ValueError, match="cache uses"):
        run_scan([point], outdir, progress=False)
    assert open(os.path.join(outdir, "manifest.json")).read() == before_manifest
    assert open(os.path.join(outdir, point.id + ".npz"), "rb").read() == before_npz
    assert open(record_path).read() == record_path_text


def test_resume_refuses_an_incomplete_cached_trajectory(tmp_path):
    point = POINTS["captured"]
    manifest_path = tmp_path / "manifest.json"
    manifest_text = json.dumps({"results": [{"id": point.id, "status": "captured"}]})
    manifest_path.write_text(manifest_text)
    with pytest.raises(ValueError, match="lacks a readable binary record"):
        run_scan([point], str(tmp_path), progress=False)
    assert manifest_path.read_text() == manifest_text


def test_grid_and_identifiers():
    grid = make_grid(rp=[2.5, 3.0], v_inf_kms=[5.0, 10.0, None], modes="f")
    assert len(grid) == 6 and len({p.id for p in grid}) == 6
    assert all(re.fullmatch(r"\w+", p.id) for p in grid)          # filesystem-safe
    with pytest.raises(ValueError, match="orbit"):
        ScanPoint(orbit="circular")
    with pytest.raises(ValueError, match="modes"):
        ScanPoint(modes="q")


#: (point, E_orb,out/E_star, closest approach/R1, min enclosure gap/R1, captured) from
#: the original code's audits/40_capture_speed_scan.csv and 41_pericenter_scan.csv.
AUDITS = [
    (ScanPoint(v_inf_kms=15.0), -0.00027046994330964813, 2.9960090769022902,
     0.8385274954140653, True),
    (ScanPoint(v_inf_kms=25.0), 0.00037290179055023424, 2.996025667806058,
     0.8384862755582677, False),
    (ScanPoint(rp=4.0), 9.535882123128273e-05, 3.99876521536016, 1.941032577001499, False),
]


@needs_legacy_stars
@pytest.mark.parametrize("point, E_out, closest, gap, captured", AUDITS)
def test_scan_reproduces_the_original_scans(point, E_out, closest, gap, captured):
    """Measured: 4e-12, 2e-15, 8e-15 relative (see test_binary_regression for 1e-10)."""
    result = run_point(point, star_dir=LEGACY_STAR_DIR)
    row = result.scalars
    assert result.status == ("captured" if captured else "escaped")
    assert row["E_orb_out_over_Estar"] == pytest.approx(E_out, rel=1e-10)
    assert row["closest_approach_over_R1"] == pytest.approx(closest, rel=1e-10)
    assert row["min_enclosure_gap_over_R1"] == pytest.approx(gap, rel=1e-10)

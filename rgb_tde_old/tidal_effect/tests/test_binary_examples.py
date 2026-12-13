r"""The three scripts run end to end on a tiny case (f modes, one period, start at 15 R1).

``binary_examples`` writes the four runs and ``summary.json`` with the original
metadata keys; ``binary_figures`` draws both overviews from those files alone;
``binary_movie --preview`` renders stills from a saved run. Physics is checked
elsewhere (test_binary_regression runs the full examples against the old code).
"""

from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import binary_examples  # noqa: E402
import binary_figures  # noqa: E402
import binary_movie  # noqa: E402

from bintides.bodies import available_stars  # noqa: E402
from bintides.io import load  # noqa: E402

pytestmark = pytest.mark.skipif(not available_stars(), reason="GYRE star files absent")

TINY = ["--modes", "f", "--periods", "1", "--start-rstar", "15", "--samples", "201"]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    assert binary_examples.main([*TINY, "--output", str(out)]) == 0
    return out


def test_examples_write_runs_and_summary(results):
    for stem in ("binary", "binary_point_mass", "capture", "capture_point_mass"):
        assert (results / f"{stem}.npz").is_file() and (results / f"{stem}.json").is_file()
    assert load(results / "binary").N == 201
    summary = json.loads((results / "summary.json").read_text())
    assert summary["binary"]["mode_initialization"] == "instantaneous adiabatic q and qdot"
    assert summary["binary"]["requested_Kepler_periods"] == 1.0
    assert summary["capture"]["start_and_outbound_radius_over_Rstar1"] == 15.0
    assert summary["capture"]["first_pass_capture"] in (True, False)


def test_single_case_keeps_the_other_summary_entry(results, tmp_path):
    out = tmp_path / "copy"
    out.mkdir()
    (out / "summary.json").write_text((results / "summary.json").read_text())
    binary_examples.main([*TINY, "--case", "capture", "--output", str(out)])
    assert set(json.loads((out / "summary.json").read_text())) == {"binary", "capture"}


def test_figures_from_saved_runs(results, tmp_path):
    for case in ("binary", "capture"):
        fig = binary_figures.overview(results, case)
        assert len(fig.axes) == 6
        fig.savefig(tmp_path / f"{case}.png", dpi=30)       # the 300-dpi export is slow
        binary_figures.plt.close(fig)
        assert (tmp_path / f"{case}.png").stat().st_size > 0


def test_movie_preview(results, tmp_path):
    args = [str(results / "capture"), "--preview", "--size", "24", "--out", str(tmp_path)]
    assert binary_movie.main(args) == 0
    assert len(list(tmp_path.glob("capture-density-preview-*.png"))) == 5
    record = json.loads((tmp_path / "capture-density-preview.json").read_text())
    assert record["min_density_factor"] > 0

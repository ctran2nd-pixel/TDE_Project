r"""Regression against the published fallback curves.

The strongest end-to-end test in the suite: it compares against the actual
:math:`\dd M/\dd\varepsilon` and :math:`\dd M/\dd T` behind the paper figures,
rather than against an intermediate array. A small representative subset runs
here; ``scripts/reproduce_paper_figures.py`` does all 60.

Tolerances are set by the estimator difference, not by either code's accuracy:
the published curves come from a radial grid crossed with random directions and
carry explicit mass weights, while this package draws equal-mass Monte-Carlo
elements. They can only agree to sampling noise, and the observed level -- a few
per cent on :math:`\dd M/\dd\varepsilon`, about twice that on the logarithmically
binned :math:`\dd M/\dd T` -- is what that noise looks like.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

PERTDE = os.environ.get("PERTDE_DIR", os.path.expanduser("~/PerTDE_relatistic"))
DATA = os.path.join(PERTDE, "Fallback_Data")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(DATA),
    reason=f"published reference curves not found at {DATA}")

from reproduce_paper_figures import compare, parse_name, run_case  # noqa: E402

#: One of each kind, spanning shallow to deep and both orbital senses.
CASES = [
    "n_e_m1_rp17.txt",
    "n_t_m1_rp17.txt",
    "rel_sch_e_m1_rp6p2.txt",
    "rel_sch_t_m1_rp6p2.txt",
    "rel_p_e_m1_rp6p2_a0p99.txt",
    "rel_r_e_m1_rp6p2_a0p99.txt",
    "rel_p_e_m2_rp5p3_a0p2.txt",
]


@pytest.mark.parametrize("fname", CASES)
def test_reproduces_published_curve(fname):
    case = parse_name(fname)
    assert case is not None, f"could not parse {fname}"
    orb, disr, cloud, units = run_case(case, n_particles=200_000, N=1201, seed=0)
    cmp = compare(case, cloud, units, orb)

    tol = 0.05 if case["observable"] == "e" else 0.10
    assert cmp["median_rel"] < tol, (
        f"{fname}: median relative difference {cmp['median_rel']:.2%}")


def test_filename_parsing_covers_every_reference_file():
    """Every shipped reference file must be understood, or it is silently skipped."""
    files = [f for f in os.listdir(DATA) if f.endswith(".txt")]
    unparsed = [f for f in files if parse_name(f) is None]
    assert not unparsed, f"unparsed reference files: {unparsed}"
    assert len(files) >= 50


def test_retrograde_files_map_to_negative_spin():
    """The sign convention is the easiest thing to get backwards."""
    assert parse_name("rel_r_e_m1_rp20_a0p2.txt")["spin"] == -0.2
    assert parse_name("rel_p_e_m1_rp20_a0p2.txt")["spin"] == +0.2
    assert parse_name("rel_sch_e_m1_rp20.txt")["spin"] == 0.0
    assert parse_name("n_e_m1_rp17.txt")["spin"] == 0.0


def test_deep_retrograde_reproduces_despite_capture():
    r"""The case where a third of the debris is swallowed still matches.

    :math:`R_p=6.2M` at :math:`a=-0.99` sits close to the retrograde marginally
    bound orbit, so capture removes a large share of the debris. Reproducing the
    published curve there exercises the capture channel, not just the periods.
    """
    case = parse_name("rel_r_t_m1_rp6p2_a0p99.txt")
    orb, disr, cloud, units = run_case(case, n_particles=200_000, N=1201, seed=0)
    assert cloud.captured_fraction > 0.05
    cmp = compare(case, cloud, units, orb)
    assert cmp["median_rel"] < 0.15

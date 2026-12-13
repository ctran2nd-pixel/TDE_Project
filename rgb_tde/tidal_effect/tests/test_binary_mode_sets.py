"""Explicit radial-order mode sets (bodies.mode_set), needed by the nonlinear couplings."""

from __future__ import annotations

import numpy as np
import pytest

from bintides import Binary, TidalBody, load_star, mode_set
from bintides.bodies import normalize_kind

STAR = "MAMS1Msun"


@pytest.fixture(scope="module")
def star():
    return load_star(STAR)


def test_mode_set_string_is_canonical():
    assert mode_set([1, -2, 0, 0]) == "n_pg:-2,0,1"
    assert normalize_kind("n_pg:-2,0,1") == "n_pg:-2,0,1"
    assert normalize_kind([0]) == "n_pg:0"
    for bad in ("n_pg:1,0", "n_pg:", "n_pg:a", "q"):
        with pytest.raises(ValueError):
            normalize_kind(bad)
    with pytest.raises(ValueError):
        mode_set([])


def test_subset_selects_exactly_those_modes_in_model_order(star):
    full = TidalBody.from_star(star, kind="all")
    sub = TidalBody.from_star(star, kind=[1, -3, 0, -1, -2, 2, 3])
    assert sub.kind == "n_pg:-3,-2,-1,0,1,2,3"
    assert list(sub.n_pg) == [o for o in full.n_pg if -3 <= o <= 3]
    take = np.isin(full.n_pg, sub.n_pg)
    for name in ("omega", "norm", "overlap", "coupling", "stiffness", "sign"):
        assert np.array_equal(getattr(sub, name), getattr(full, name)[take]), name


def test_family_and_equivalent_set_agree(star):
    f = TidalBody.from_star(star, kind="f")
    s = TidalBody.from_star(star, kind=[0])
    for name in ("n_pg", "omega", "norm", "overlap", "coupling"):
        assert np.array_equal(getattr(f, name), getattr(s, name))


def test_missing_order_raises(star):
    with pytest.raises(ValueError, match="no mode with radial order"):
        TidalBody.from_star(star, kind=[0, 99])


def test_spec_round_trip_with_mode_set(star):
    body = TidalBody.from_star(star, kind=[-1, 0, 1])
    again = TidalBody.from_spec(body.spec())
    assert again.kind == body.kind
    assert np.array_equal(again.n_pg, body.n_pg)
    again = TidalBody.from_spec(body.spec(), from_files=False)
    assert np.array_equal(again.overlap, body.overlap)
    binary = Binary(body, TidalBody.from_star(star, kind="f"))
    assert Binary.from_spec(binary.spec()).body1.kind == body.kind

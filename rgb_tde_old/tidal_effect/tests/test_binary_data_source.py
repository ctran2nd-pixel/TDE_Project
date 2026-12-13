r"""Current-GYRE selection is explicit, portable, and never silently stale."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import bintides.bodies as bodies
from bintides.bodies import (DEFAULT_STAR_DIR, TidalBody, available_stars, default_star_dir,
                             load_star)
from bintides.couplings import Couplings
from bintides.matching.build import _default_eos_path
from conftest import LEGACY_STAR_DIR, needs_legacy_stars


ROOT = Path(__file__).resolve().parents[1]
CURRENT = (ROOT.parent / "results" / "gyre_results" / "mams").resolve()
MESA = (ROOT.parent / "mesa" / "mams" / "models").resolve()


def _real(dataset) -> np.ndarray:
    data = dataset[:]
    return np.asarray(data["re"] if data.dtype.names else data, dtype=float)


def test_default_source_is_the_repository_current_collection(monkeypatch):
    monkeypatch.setenv("PERTDE_STAR_DIR", "/not/bintides")
    monkeypatch.setenv("PERTDE_STAR_FILES", "/also/not/bintides")
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    assert Path(DEFAULT_STAR_DIR).resolve() == CURRENT
    assert Path(default_star_dir()) == CURRENT
    names = set(available_stars())
    assert len(names) == 28
    assert {"MAMS1p5Msun", "MAMS3p01Msun", "MAMS5p1Msun"} <= names


def test_bintides_override_is_explicit_and_pertde_does_not_fallback(monkeypatch, tmp_path):
    missing = tmp_path / "missing-gyre"
    monkeypatch.setenv("BINTIDES_STAR_DIR", str(missing))
    monkeypatch.setenv("PERTDE_STAR_DIR", str(CURRENT))
    monkeypatch.setenv("PERTDE_STAR_FILES", str(CURRENT))
    assert default_star_dir() == str(missing.resolve())
    with pytest.raises(FileNotFoundError, match=str(missing.resolve())):
        load_star("MAMS1Msun")

    # An explicit function argument wins over the process-wide bintides choice.
    star = load_star("MAMS1Msun", star_dir=str(CURRENT))
    assert Path(star.source_dir) == CURRENT / "MAMS1Msun"


def test_missing_current_inputs_do_not_fall_back_to_pertde(monkeypatch, tmp_path):
    missing = tmp_path / "missing-current-gyre"
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    monkeypatch.setenv("PERTDE_STAR_DIR", str(CURRENT))
    monkeypatch.setattr(bodies, "DEFAULT_STAR_DIR", str(missing))
    with pytest.raises(FileNotFoundError, match=str(missing.resolve())):
        load_star("MAMS1Msun")


def test_current_loader_matches_raw_summary_and_eigenfunctions(monkeypatch):
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    star = load_star("MAMS1Msun")
    directory = CURRENT / "MAMS1Msun"
    assert Path(star.source_dir) == directory
    with h5py.File(directory / "summary.h5", "r") as summary:
        np.testing.assert_array_equal(star.n_pg, summary["n_pg"][:])
        np.testing.assert_array_equal(star.omega, _real(summary["omega"]))
    index = int(np.flatnonzero(star.n_pg == 2)[0])
    with h5py.File(directory / "detail.l2.n+2.h5", "r") as detail:
        np.testing.assert_array_equal(star.xi_r[index], _real(detail["xi_r"]))
        np.testing.assert_array_equal(star.xi_h[index], _real(detail["xi_h"]))


def test_current_mesa_models_are_identical_to_their_gyre_inputs(monkeypatch):
    """Every selected GYRE model has its paired copied MAMS input and EOS table."""
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    names = available_stars(str(CURRENT))
    assert len(names) == 28
    for name in names:
        gyre_model = CURRENT / name / f"{name}.mesa"
        mesa_model = MESA / name / f"{name}.mesa"
        assert gyre_model.is_file()
        assert mesa_model.is_file()
        assert (MESA / name / "pulse_extras.dat").is_file()
        assert gyre_model.read_bytes() == mesa_model.read_bytes()


def test_twin_linear_and_cubic_share_one_current_star_and_source_eos(monkeypatch):
    """The twin comparison reuses one body; matching follows that GYRE source."""
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    module = importlib.import_module("scripts.nonlinear_twin_run.pipeline.twin_run")
    cfg = module.RunConfig(star="MAMS1Msun", modes=(2,), models=("linear", "cubic"))
    body = module.make_body(cfg)
    twins = module.make_binaries(body, Couplings.zeros(body), cfg.models)
    assert Path(body.star.source_dir) == CURRENT / cfg.star
    assert Path(_default_eos_path(body)) == MESA / cfg.star / "pulse_extras.dat"
    for binary in twins.values():
        assert binary.body1 is body
        assert binary.body2 is body


def test_load_star_is_fresh_when_its_hdf5_input_changes(tmp_path):
    """bintides bypasses pertde's in-memory cache for scientifically mutable inputs."""
    import shutil

    copied = tmp_path / "gyre"
    shutil.copytree(CURRENT / "MAMS1Msun", copied / "MAMS1Msun")
    first = load_star("MAMS1Msun", star_dir=str(copied))
    summary = copied / "MAMS1Msun" / "summary.h5"
    with h5py.File(summary, "r+") as data:
        omega = data["omega"][:]
        if omega.dtype.names:
            omega["re"][0] *= 1.01
        else:
            omega[0] *= 1.01
        data["omega"][:] = omega
    second = load_star("MAMS1Msun", star_dir=str(copied))
    assert second is not first
    assert second.omega[0] == pytest.approx(first.omega[0] * 1.01)


@needs_legacy_stars
def test_star_specs_replay_their_recorded_legacy_source(monkeypatch):
    """Saved legacy trajectories remain replayable only through their recorded source."""
    monkeypatch.delenv("BINTIDES_STAR_DIR", raising=False)
    legacy = TidalBody.from_star(load_star("MAMS1Msun", star_dir=LEGACY_STAR_DIR), kind="all")
    spec = legacy.spec()
    replayed = TidalBody.from_spec(spec)
    assert Path(replayed.star.source_dir).parent == Path(LEGACY_STAR_DIR)
    with pytest.raises(ValueError, match="no longer reproduce"):
        TidalBody.from_spec(spec, star_dir=str(CURRENT))


def test_nonlinear_pipeline_uses_the_same_dynamic_default(monkeypatch, tmp_path):
    monkeypatch.setenv("BINTIDES_STAR_DIR", str(tmp_path))
    module = importlib.import_module("scripts.nonlinear_twin_run.pipeline.twin_run")
    assert module.RunConfig().star_dir == str(tmp_path.resolve())

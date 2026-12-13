r"""Tests for saving and loading trajectories.

What a saved run must guarantee (the old ``Simulation.save`` and audit 48,
plus what the old format lacked):

* arrays round-trip bit for bit and load with ``allow_pickle=False``;
* the ``.npz`` / ``.json`` pair always shares one stem, whatever suffix was
  given;
* a record that is not strict JSON (``nan``, ``inf``, arrays) is refused
  *before* anything is written;
* the record carries the binary's spec, so the system can be rebuilt and every
  diagnostic recomputed bit-identically from the saved states -- the old
  format stored only star names and mode orders.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides import __version__  # noqa: E402
from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.diagnostics import observables  # noqa: E402
from bintides.io import FORMAT, load, save  # noqa: E402
from bintides.types import Events, Trajectory  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")

@pytest.fixture(scope="module")
def binary() -> Binary:
    """0p15 + 0p3, all modes: 11 + 31 modes, as ``traj__bound_unequal``."""
    if not (HAVE_LEGACY_STARS and os.path.isdir(GOLDEN)):
        pytest.skip("legacy PerTDE GYRE star files or binary goldens absent")
    return Binary(TidalBody.from_star(load_star("MAMS0p15Msun", star_dir=LEGACY_STAR_DIR)),
                  TidalBody.from_star(load_star("MAMS0p3Msun", star_dir=LEGACY_STAR_DIR)))


@pytest.fixture(scope="module")
def traj(binary) -> Trajectory:
    z = np.load(os.path.join(GOLDEN, "traj__bound_unequal.npz"))
    meta = json.loads(str(z["meta_json"]))
    idx = np.arange(0, z["t"].size, 25)
    events = Events(np.array(meta["pericenter_times"]), z["y"][:, idx[1:3]])
    solver = {"method": "DOP853", "rtol": 1e-10, "atol": 2e-13, "max_step": None,
              "nfev": np.int64(meta["nfev"]), "accepted_steps": meta["accepted_steps"],
              "seconds": 1.5}
    return Trajectory(z["t"][idx], z["y"][:, idx], binary.layout, "time_limit", events,
                      solver=solver,
                      meta={"label": "bound_unequal", "binary": binary.spec(),
                            "initial": {"kind": "eccentric", "a": 2.02, "e": 0.2}})


def _files(path) -> list:
    return sorted(os.listdir(path))


def test_round_trip_is_bit_exact(traj, tmp_path):
    path = save(traj, tmp_path / "run.npz")
    assert path == tmp_path / "run.npz" and _files(tmp_path) == ["run.json", "run.npz"]
    back = load(path)
    assert np.array_equal(back.t, traj.t) and np.array_equal(back.y, traj.y)
    assert np.array_equal(back.pericentres.times, traj.pericentres.times)
    assert np.array_equal(back.pericentres.states, traj.pericentres.states)
    assert back.termination == traj.termination
    assert back.layout.n_modes == traj.layout.n_modes
    assert back.meta == json.loads(json.dumps(traj.meta))
    assert back.solver["nfev"] == int(traj.solver["nfev"]) and back.solver["max_step"] is None
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["format"] == FORMAT and record["version"] == __version__
    with np.load(path, allow_pickle=False) as data:
        assert all(data[k].dtype == np.float64 for k in data.files)


def test_saved_run_rebuilds_the_binary_and_its_diagnostics(binary, traj, tmp_path):
    """From the record alone: same mode data, bit-identical observables."""
    back = load(save(traj, tmp_path / "run"))
    for from_files in (True, False):
        rebuilt = Binary.from_spec(back.meta["binary"], from_files=from_files)
        assert np.array_equal(rebuilt.coupling, binary.coupling)
        a, b = observables(rebuilt, back), observables(binary, traj)
        for key in a:
            assert np.array_equal(a[key], b[key]), key


def test_one_stem_whatever_the_suffix(traj, tmp_path):
    assert save(traj, tmp_path / "custom.data") == tmp_path / "custom.data.npz"
    assert save(traj, tmp_path / "extensionless") == tmp_path / "extensionless.npz"
    assert save(traj, str(tmp_path / "deep" / "dir" / "x.npz")) == tmp_path / "deep/dir/x.npz"
    assert set(_files(tmp_path)) == {"custom.data.json", "custom.data.npz", "deep",
                                     "extensionless.json", "extensionless.npz"}
    assert np.array_equal(load(tmp_path / "custom.data").y, traj.y)
    assert np.array_equal(load(tmp_path / "extensionless.npz").t, traj.t)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_json_numbers_are_refused_before_writing(traj, tmp_path, bad):
    meta = dict(traj.meta, note=bad)
    broken = Trajectory(traj.t, traj.y, traj.layout, traj.termination, traj.pericentres,
                        traj.solver, meta)
    with pytest.raises(ValueError, match="strict JSON"):
        save(broken, tmp_path / "bad.npz")
    solver = dict(traj.solver, max_step=bad)
    broken = Trajectory(traj.t, traj.y, traj.layout, traj.termination, traj.pericentres,
                        solver, traj.meta)
    with pytest.raises(ValueError, match="strict JSON"):
        save(broken, tmp_path / "bad.npz")
    assert _files(tmp_path) == []


def test_arrays_in_the_record_are_refused(traj, tmp_path):
    meta = dict(traj.meta, a=np.arange(3))
    broken = Trajectory(traj.t, traj.y, traj.layout, traj.termination, traj.pericentres,
                        traj.solver, meta)
    with pytest.raises(TypeError, match="numpy array"):
        save(broken, tmp_path / "bad")
    assert _files(tmp_path) == []


def test_the_binary_record_is_required_and_checked(binary, traj, tmp_path):
    bare = Trajectory(traj.t, traj.y, traj.layout, traj.termination, traj.pericentres,
                      traj.solver, {"label": "no binary"})
    with pytest.raises(ValueError, match="binary"):
        save(bare, tmp_path / "a")
    back = load(save(bare, tmp_path / "a", binary=binary))
    assert back.meta["binary"] == json.loads(json.dumps(binary.spec()))
    assert back.meta["label"] == "no binary"

    other = Binary(binary.body1, TidalBody.from_star(
        load_star("MAMS0p3Msun", star_dir=LEGACY_STAR_DIR), kind="g"))
    with pytest.raises(ValueError, match="differs"):
        save(traj, tmp_path / "b", binary=other)
    swapped = Binary(binary.body2, binary.body1)
    with pytest.raises(ValueError, match="differs"):
        save(traj, tmp_path / "c", binary=swapped)
    small = Binary(binary.body1, TidalBody.from_star(
        load_star("MAMS0p3Msun", star_dir=LEGACY_STAR_DIR), kind="f"))
    with pytest.raises(ValueError, match="modes"):
        save(bare, tmp_path / "d", binary=small)
    assert sorted(_files(tmp_path)) == ["a.json", "a.npz"]


def test_load_refuses_foreign_or_incomplete_files(traj, tmp_path):
    path = save(traj, tmp_path / "run")
    record = json.loads((tmp_path / "run.json").read_text())
    (tmp_path / "run.json").write_text(json.dumps(dict(record, format="something/1")))
    with pytest.raises(ValueError, match="format"):
        load(path)
    (tmp_path / "run.json").unlink()
    with pytest.raises(FileNotFoundError):
        load(path)
    with pytest.raises(TypeError):
        save(traj.y, tmp_path / "x")


def test_empty_events_round_trip(binary, traj, tmp_path):
    quiet = Trajectory(traj.t, traj.y, traj.layout, "outbound_radius",
                       Events.empty(traj.layout.size), {}, traj.meta)
    back = load(save(quiet, tmp_path / "q"))
    assert len(back.pericentres) == 0 and back.pericentres.states.shape == (traj.layout.size, 0)
    assert back.solver == {} and back.termination == "outbound_radius"


def test_evolve_output_saves_and_loads(tmp_path):
    """End to end with C's ``evolve``, once it exists (optional)."""
    try:
        from bintides.evolve import evolve
        from bintides.initial import eccentric
    except Exception as exc:                                     # noqa: BLE001
        pytest.skip(f"bintides.evolve not available: {exc}")
    pair = Binary(TidalBody.from_star(load_star("MAMS0p15Msun"), kind="f"),
                  TidalBody.from_star(load_star("MAMS0p15Msun"), kind="f"))
    run = evolve(pair, eccentric(pair, 6 * pair.radii[0], 0.3), 20.0, samples=101,
                 label="io-e2e")
    back = load(save(run, tmp_path / "e2e"))
    assert np.array_equal(back.y, run.y) and back.termination == run.termination
    assert back.meta["label"] == "io-e2e"
    assert np.array_equal(Binary.from_spec(back.meta["binary"]).coupling, pair.coupling)

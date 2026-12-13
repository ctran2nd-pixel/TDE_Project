r"""Save and load trajectories: arrays in ``.npz``, everything else in ``.json``.

A saved run is two files with one stem: ``<stem>.npz`` holds the time grid, the
states and the pericentre events (all float64, loadable with
``allow_pickle=False``), and ``<stem>.json`` holds the record -- the binary's
:meth:`Binary.spec`, the solver settings and statistics, the run's ``meta``,
the termination, and the package version. The spec stores the mode data actually
integrated. Linear systems can be rebuilt directly; nonlinear specs additionally
record a coefficient content hash and require those matching external coupling
arrays before their dynamics or diagnostics can be recomputed.

Design notes
------------
* **States only.** Diagnostics are not stored: they are a pure function of the
  states (:mod:`bintides.diagnostics`), so storing them would only create a
  second copy that can disagree with the first.
* **Strict JSON, checked first.** The record is serialised with
  ``allow_nan=False`` *before* either file is written, so a ``nan`` or ``inf``
  leaves nothing behind (the original ``Simulation.save``, audit 48). Numpy scalars
  are converted; numpy arrays in ``meta`` or ``solver`` are refused rather than
  silently turned into lists that would not round-trip.
* **One stem.** A path whose suffix is not ``.npz`` gets ``.npz`` appended
  (``run.data`` -> ``run.data.npz`` + ``run.data.json``), and the JSON name is
  derived from the normalised path, so the two always pair up.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .bodies import Binary
from .types import Events, StateLayout, Trajectory

#: Format tag written to, and required in, every record.
FORMAT = "bintides.Trajectory/1"


def _npz_path(path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else Path(str(path) + ".npz")


def _json_default(obj):
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        raise TypeError(f"numpy array of shape {obj.shape} in the run record; store a "
                        "list (.tolist()) so that it round-trips")
    raise TypeError(f"{type(obj).__name__} is not JSON-serialisable")


def save(traj: Trajectory, path, *, binary: Binary | None = None) -> Path:
    r"""Write ``<stem>.npz`` (arrays) and ``<stem>.json`` (record).

    Parameters
    ----------
    traj : Trajectory
    path : str or Path
        Destination; ``.npz`` is appended unless it is already the suffix.
        Parent directories are created.
    binary : Binary, optional
        Recorded as ``meta["binary"]``. Needed when the trajectory's ``meta``
        has no ``"binary"`` spec; if both are present they must agree.

    Returns
    -------
    Path
        The ``.npz`` path actually written.

    Raises
    ------
    ValueError
        No binary record available, a record that disagrees with ``binary`` or
        with the state layout, or metadata that is not strict JSON (``nan``,
        ``inf``). Nothing is written in these cases.
    TypeError
        Metadata holding objects JSON cannot represent (e.g. numpy arrays).
    """
    from . import __version__

    if not isinstance(traj, Trajectory):
        raise TypeError(f"save needs a Trajectory, got {type(traj).__name__}")
    meta = dict(traj.meta)
    if binary is not None:
        spec = binary.spec()
        if "binary" in meta and json.dumps(meta["binary"], sort_keys=True) != json.dumps(
                spec, sort_keys=True):
            raise ValueError("traj.meta['binary'] differs from the binary passed to save")
        if binary.n_modes != traj.layout.n_modes:
            raise ValueError(f"binary has {binary.n_modes} modes, the trajectory "
                             f"{traj.layout.n_modes}")
        meta["binary"] = spec
    if "binary" not in meta:
        raise ValueError("the trajectory carries no binary record (meta['binary']); pass "
                         "binary=... so the saved run can be re-analysed")
    n_recorded = sum(len(b.get("n_pg", ())) for b in meta["binary"].get("bodies", ()))
    if n_recorded != traj.layout.n_modes:
        raise ValueError(f"meta['binary'] records {n_recorded} modes, the trajectory has "
                         f"{traj.layout.n_modes}")

    npz = _npz_path(path)
    record = {
        "format": FORMAT,
        "version": __version__,
        "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_modes": traj.layout.n_modes,
        "n_samples": traj.N,
        "termination": traj.termination,
        "solver": traj.solver,
        "meta": meta,
    }
    try:
        text = json.dumps(record, indent=2, allow_nan=False, default=_json_default) + "\n"
    except ValueError as exc:
        raise ValueError(f"run record for {npz} is not strict JSON: {exc}") from exc

    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, t=traj.t, y=traj.y,
                        pericentre_times=traj.pericentres.times,
                        pericentre_states=traj.pericentres.states)
    npz.with_suffix(".json").write_text(text)
    return npz


def load(path) -> Trajectory:
    r"""Read a trajectory written by :func:`save`.

    Parameters
    ----------
    path : str or Path
        The ``.npz`` path, or the same stem given to :func:`save`.

    Returns
    -------
    Trajectory
        ``meta["binary"]`` is the binary record; rebuild with
        :meth:`Binary.from_spec`.

    Raises
    ------
    FileNotFoundError
        If either file is missing.
    ValueError
        If the record's format tag is not :data:`FORMAT`, or the arrays do not
        match the record.
    """
    npz = _npz_path(path)
    record_path = npz.with_suffix(".json")
    for p in (npz, record_path):
        if not p.is_file():
            raise FileNotFoundError(f"no saved run at {p}")
    record = json.loads(record_path.read_text())
    if record.get("format") != FORMAT:
        raise ValueError(f"{record_path} is not a {FORMAT} record "
                         f"(format={record.get('format')!r})")
    with np.load(npz, allow_pickle=False) as data:
        t, y = data["t"], data["y"]
        times, states = data["pericentre_times"], data["pericentre_states"]
    layout = StateLayout(int(record["n_modes"]))
    if t.size != record["n_samples"]:
        raise ValueError(f"{npz} holds {t.size} samples, the record says "
                         f"{record['n_samples']}")
    return Trajectory(t=t, y=y, layout=layout, termination=record["termination"],
                      pericentres=Events(times, states.reshape(layout.size, times.size)),
                      solver=record["solver"], meta=record["meta"])

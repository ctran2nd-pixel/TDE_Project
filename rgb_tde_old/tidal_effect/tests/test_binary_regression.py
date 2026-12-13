r"""Every golden trajectory of the original code, re-run with ``bintides``.

``goldens/binary/traj__*.npz`` hold 17 runs of the frozen package: the two
examples and their point-mass controls, an unequal binary, four more
encounters, two circular orbits and a contact-terminated fall. Each is
recomputed from the parameters in ``manifest.json`` -- the examples through
``scripts/binary_examples.py`` (so through :func:`bintides.scan.simulate`, step
cap :math:`0.12\,t_1`), the others with the same initial-state constructor and
solver settings -- and compared: time grid, solver step counts, termination,
states and all sixteen diagnostics at the stored samples, pericentre events,
the run metadata key by key, and the capture verdicts. The goldens store
``diag_*`` with time first; they are moved to the last axis here.

Tolerance: :math:`10^{-10}`, relative to each state block :math:`(R,V,u,p)` and
to each diagnostic's natural scale (orbital energy for energies,
:math:`\mu R_{\max}V_{\max}` for angular momenta, :math:`V_{\max}`,
:math:`R_{\max}`, else the quantity's own maximum). DOP853 takes exactly the
old code's steps here (``nfev`` and accepted steps are asserted equal), so the
runs differ only by rounding: pertde's loader reproduces the old overlaps
:math:`D` to about :math:`10^{-12}` relative and the right-hand side sums in
another order. Over eight periods of the phase-sensitive bound run that grows
to :math:`5.5\times10^{-12}` (the :math:`p` block), the worst case; the old
code re-run against its own frozen output scattered by :math:`6.6\times10^{-13}`.
The tolerance leaves a factor 20 for another platform's rounding, while a
:math:`10^{-8}` relative change in one overlap integral already moves the mode
block by :math:`10^{-8}` (measured). Round-off measures in the metadata (energy
and angular-momentum drift) are capped, not compared; wall time is ignored.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from binary_examples import CONTROL_SAMPLES, run_case  # noqa: E402

from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.capture import classify  # noqa: E402
from bintides.diagnostics import apsidal_advance, observables, run_summary  # noqa: E402
from bintides.evolve import evolve  # noqa: E402
from bintides.initial import circular, from_position_velocity  # noqa: E402
from bintides.scan import ScanPoint  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS  # noqa: E402

GOLDEN = os.path.join(ROOT, "goldens", "binary")
TOL = 1e-10

pytestmark = pytest.mark.skipif(
    not (HAVE_LEGACY_STARS and os.path.exists(os.path.join(GOLDEN, "manifest.json"))),
    reason="legacy PerTDE GYRE star files or binary goldens absent")

#: Keyword names of the old example functions -> ScanPoint fields.
OLD_KWARGS = {"star1": "star1", "star2": "star2", "modes": "modes",
              "semimajor_axis_radii": "a", "eccentricity": "e", "periods": "periods",
              "pericenter_radii": "rp", "v_infinity_kms": "v_inf_kms",
              "start_radius_radii": "start"}

#: Round-off measures in the metadata: they scatter by factors of 2-4 between
#: reruns of the old code itself, so only their order of magnitude is compared.
ROUNDOFF = {"max_abs_energy_error", "relative_angular_momentum_error",
            "energy_error_over_reference_scale", "energy_error_over_exchange_scale"}

EXACT_LISTS = {"star_names", "mode_orders"}
ENERGIES = {"E_orb", "E_modes", "E_interaction", "E_total"}
ANGULAR_MOMENTA = {"J_orb", "J_modes", "J_total"}


def _manifest() -> list[dict]:
    with open(os.path.join(GOLDEN, "manifest.json")) as fh:
        return json.load(fh)["trajectories"]


def _names() -> list[str]:
    if not os.path.exists(os.path.join(GOLDEN, "manifest.json")):
        return []
    names = []
    for case in _manifest():
        names.append(case["id"])
        if "control" in case["files"]:
            names.append(case["id"] + "__control")
    return names


NAMES = _names()
CAPTURES = [n for n in NAMES if n.startswith("capture_")]


@functools.lru_cache(maxsize=None)
def golden(name: str) -> dict:
    with np.load(os.path.join(GOLDEN, f"traj__{name}.npz")) as z:
        data = {key: z[key] for key in z.files}
    data["meta"] = json.loads(str(data.pop("meta_json")))
    return data


@functools.lru_cache(maxsize=None)
def _star(name: str):
    return load_star(name, star_dir=LEGACY_STAR_DIR)


@functools.lru_cache(maxsize=None)
def rerun(name: str):
    """``(binary, traj, summary)`` for one golden, recomputed (once per session)."""
    cid, _, control = name.partition("__")
    case = next(c for c in _manifest() if c["id"] == cid)
    if case.get("example"):
        orbit = "bound" if case["example"] == "bound_binary" else "encounter"
        point = ScanPoint(orbit=orbit, **{OLD_KWARGS[k]: v for k, v in case["kwargs"].items()})
        if control:
            point = dataclasses.replace(point, modes="none", samples=CONTROL_SAMPLES)
        return run_case(point, golden(name)["meta"]["label"], LEGACY_STAR_DIR)

    con = case["construction"]
    pair = con.get("pair", [["MAMS0p15Msun", "all"]] * 2)
    binary = Binary(*(TidalBody.from_star(_star(s), kind=k) for s, k in pair))
    if cid.startswith("circular"):
        y0, Omega = circular(binary, con["separation"])
        t_end = con["periods"] * 2 * math.pi / Omega
        assert 0.12 * binary.body1.dynamical_time == pytest.approx(con["max_step"], rel=1e-15)
        max_step = 0.12 * binary.body1.dynamical_time
    else:
        y0 = from_position_velocity(binary, [con["R0"], 0, 0], [con["V0"], 0, 0], "zero")
        t_end, max_step = con["t_end"], np.inf
    traj = evolve(binary, y0, t_end, samples=con["samples"], rtol=con["rtol"],
                  atol=con["atol"], max_step=max_step, label=con.get("label", cid))
    return binary, traj, run_summary(binary, traj)


def _sampled(name: str):
    binary, traj, _ = rerun(name)
    return binary, traj.y[:, golden(name)["sample_indices"]]


# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_grid_steps_and_termination(name):
    g = golden(name)
    _, traj, _ = rerun(name)
    assert traj.N == int(g["n_full"])
    assert np.max(np.abs(traj.t - g["t_full"])) <= TOL * g["t_full"][-1]
    assert traj.termination == g["meta"]["termination"]
    assert traj.solver["nfev"] == g["meta"]["nfev"]
    assert traj.solver["accepted_steps"] == g["meta"]["accepted_steps"]


@pytest.mark.parametrize("name", NAMES)
def test_states(name):
    binary, y = _sampled(name)
    new, old = binary.layout.unpack(y), binary.layout.unpack(golden(name)["y"])
    for block, a, b in zip("RVup", new, old):
        scale = np.max(np.abs(b)) if b.size else 0.0
        assert np.max(np.abs(a - b), initial=0.0) <= TOL * scale, f"{name}: block {block}"


@pytest.mark.parametrize("name", NAMES)
def test_diagnostics(name):
    g = golden(name)
    binary, y = _sampled(name)
    V = binary.layout.unpack(g["y"])[1]
    r_max, v_max = np.max(g["diag_separation"]), np.max(np.linalg.norm(V, axis=0))
    for key, value in observables(binary, y).items():
        old = np.moveaxis(g["diag_" + key], 0, -1)
        if key in ENERGIES:
            scale = np.max(np.abs(g["diag_E_orb"]))
        elif key in ANGULAR_MOMENTA:
            scale = binary.mu * r_max * v_max
        elif key == "radial_velocity":
            scale = v_max
        elif key in ("separation", "surface_enclosure_gap"):
            scale = r_max
        elif key == "eccentricity":
            scale = 1.0
        else:
            scale = np.max(np.abs(old))
        assert np.max(np.abs(value - old)) <= TOL * scale, f"{name}: {key}"


@pytest.mark.parametrize("name", NAMES)
def test_pericentre_events(name):
    g = golden(name)
    _, traj, _ = rerun(name)
    if name.startswith("circular"):
        # Roots of rdot == 0 by rounding: their number is not reproducible, and
        # they must not define an apsidal advance.
        assert np.ptp(traj.separation) <= 1e-12 * np.mean(traj.separation)
        assert traj.circular_to_rounding and "not pericentres" in traj.summary()
        with pytest.raises(ValueError, match="circular to rounding"):
            apsidal_advance(traj)
        return
    assert not traj.circular_to_rounding and "not pericentres" not in traj.summary()
    times = np.asarray(g["meta"]["pericenter_times"])
    assert len(traj.pericentres) == times.size
    assert np.max(np.abs(traj.pericentres.times - times), initial=0.0) <= TOL * traj.t[-1]


@pytest.mark.parametrize("name", NAMES)
def test_metadata(name):
    """Every key of the old metadata, recomputed (renamed key: see capture.py)."""
    old = dict(golden(name)["meta"])
    if "energy_transferred_to_modes_joule" in old:
        old["final_mode_energy_joule"] = old.pop("energy_transferred_to_modes_joule")
    _, _, new = rerun(name)
    assert set(old) <= set(new)
    for key, value in old.items():
        got = new[key]
        if key == "integration_seconds" or (key.startswith("pericenter")
                                            and name.startswith("circular")):
            continue                                    # wall time; roundoff events
        if key in ROUNDOFF:
            assert (got == value == 0) or 0.1 <= got / value <= 10, key
        elif isinstance(value, (str, bool)) or value is None or key in EXACT_LISTS:
            assert got == value, key
        elif key == "pericenter_angles":
            wrapped = np.angle(np.exp(1j * (np.asarray(got) - np.asarray(value))))
            assert np.max(np.abs(wrapped), initial=0.0) <= TOL, key
        else:
            got, value = np.asarray(got, dtype=float), np.asarray(value, dtype=float)
            # The capture margins contain 10 max|dH|; an exchange scale without exchange is
            # itself round-off.
            atol = {"capture_energy_margin_with_interaction_and_error": 1e-14,
                    "endpoint_orbital_energy_upper_bound": 1e-14,
                    "energy_exchange_scale": 1e-15}.get(key, 0.0)
            scale = np.max(np.abs(value), initial=0.0)
            assert np.allclose(got, value, rtol=0, atol=TOL * scale + atol), key


@pytest.mark.parametrize("name", CAPTURES)
def test_capture_verdicts(name):
    binary, traj, _ = rerun(name)
    old = golden(name)["meta"]
    result = classify(binary, traj)
    if name.endswith("__control"):
        assert not result.captured and result.E_orb_out > 0
        return
    assert result.captured == old["first_pass_capture"]
    assert result.phase_robust == old["endpoint_phase_robust_binding"]
    assert result.E_orb_out == pytest.approx(old["E_orb_final"], rel=TOL)

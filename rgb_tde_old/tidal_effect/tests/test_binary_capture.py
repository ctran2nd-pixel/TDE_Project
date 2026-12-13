r"""Tests for the first-passage capture classifier.

The goldens are the old capture example's runs (``traj__capture_*.npz``):
the default (captured), rp = 3.5 R1 and v = 20 km/s (escape), f modes only and
an unequal pair (captured), and the point-mass controls. A trajectory is
rebuilt from each golden's saved states, classified, and compared with the
metadata the old example wrote for it. The states are thinned (every 5th or
10th sample), which can only lower the measured drift
:math:`\max|H-H_0|`, so the numerical margin is compared to within ten times
the old drift; everything evaluated at the endpoint agrees to rounding.

Then the branches the goldens do not reach: contact, the time limit, a
negative orbital energy inside the margin, and the requests that make no sense
(no backreaction, an outbound radius the run did not stop at).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.capture import CaptureResult, classify, outbound_bound  # noqa: E402
from bintides.diagnostics import energies  # noqa: E402
from bintides.types import Events, Trajectory  # noqa: E402
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")

pytestmark = pytest.mark.skipif(
    not (HAVE_LEGACY_STARS and os.path.isdir(GOLDEN)),
    reason="legacy PerTDE GYRE star files or binary goldens absent")

CAPTURE_CASES = ["capture_default", "capture_rp3p5", "capture_v20", "capture_fonly",
                 "capture_unequal"]

#: The old example's capture keys that are outputs of the classification.
OLD_CAPTURE_KEYS = {
    "first_pass_capture", "capture_energy_margin_with_interaction_and_error",
    "permanent_capture_established", "outgoing_interaction_phase_bound",
    "endpoint_orbital_energy_upper_bound", "endpoint_phase_robust_binding",
    "endpoint_phase_bound_note", "E_orb_initial_in_stellar_units",
    "E_orb_final_in_stellar_units",
}
OLD_OSCULATING_KEYS = {
    "outgoing_osculating_a_over_Rstar1", "outgoing_osculating_e",
    "inferred_Kepler_return_period_days", "inferred_apocenter_over_Rstar1",
    "return_period_note",
}


def _kind(name: str, orders: list) -> str:
    if not orders:
        return "none"
    body = TidalBody.from_star(load_star(name, star_dir=LEGACY_STAR_DIR))
    for kind in ("all", "g", "f", "p"):
        if body.n_pg[body.mode_indices(kind)].tolist() == list(orders):
            return kind
    raise ValueError(f"no mode family of {name} has orders {orders}")


def golden(case: str, termination: str | None = None):
    """``(binary, trajectory, old metadata)`` rebuilt from ``traj__<case>.npz``."""
    z = np.load(os.path.join(GOLDEN, f"traj__{case}.npz"))
    meta = json.loads(str(z["meta_json"]))
    binary = Binary(*(TidalBody.from_star(load_star(n, star_dir=LEGACY_STAR_DIR), kind=_kind(n, o))
                      for n, o in zip(meta["star_names"], meta["mode_orders"])))
    traj = Trajectory(z["t"], z["y"], binary.layout, termination or meta["termination"],
                      Events.empty(binary.layout.size), meta={"label": meta["label"]})
    return binary, traj, meta


def _outbound(meta: dict, coupled_meta: dict | None = None) -> float:
    m = coupled_meta or meta
    return m["start_and_outbound_radius_over_Rstar1"] * m["radii_rsun"][0]


# ----------------------------------------------------------------------
# the goldens
# ----------------------------------------------------------------------
@pytest.mark.parametrize("case", CAPTURE_CASES)
def test_classification_reproduces_the_old_capture_metadata(case):
    binary, traj, meta = golden(case)
    result = classify(binary, traj, _outbound(meta))
    assert isinstance(result, CaptureResult)
    assert result.captured is meta["first_pass_capture"]
    assert result.reached_outbound and result.termination == "outbound_radius"
    assert result.permanent is False

    assert result.E_orb_out == pytest.approx(meta["E_orb_final"], rel=1e-14)
    assert result.E_orb_in == pytest.approx(meta["E_orb_initial"], rel=1e-14)
    assert result.E_int_out == pytest.approx(meta["E_interaction_final"], rel=1e-13)
    np.testing.assert_allclose(result.E_modes_out, meta["E_modes_final"], rtol=1e-13)
    assert result.endpoint_bound == pytest.approx(meta["outgoing_interaction_phase_bound"],
                                                  rel=1e-13)
    # rounding in H differs at 1e-20; thinning can only lower the drift further
    assert result.energy_error <= 1.01 * meta["max_abs_energy_error"]
    slack = 10 * meta["max_abs_energy_error"] + 1e-14 * abs(meta["E_orb_final"])
    assert result.margin == pytest.approx(
        meta["capture_energy_margin_with_interaction_and_error"], abs=slack)
    assert result.endpoint_upper_bound == pytest.approx(
        meta["endpoint_orbital_energy_upper_bound"], abs=slack)
    assert result.phase_robust is meta["endpoint_phase_robust_binding"]

    record = result.metadata(binary)
    json.dumps(record, allow_nan=False)
    for key in ("E_orb_initial_in_stellar_units", "E_orb_final_in_stellar_units"):
        assert record[key] == pytest.approx(meta[key], rel=1e-14)
    assert record["final_mode_energy_joule"] == pytest.approx(
        meta["energy_transferred_to_modes_joule"], rel=1e-14)
    expected = OLD_CAPTURE_KEYS | (OLD_OSCULATING_KEYS if meta["E_orb_final"] < 0 else set())
    assert set(record) == expected | {"capture_reason", "final_mode_energy_joule"}
    assert set(meta) >= expected
    for key in OLD_OSCULATING_KEYS & set(meta) - {"return_period_note"}:
        assert record[key] == pytest.approx(meta[key], rel=1e-13), key


def test_default_capture_numbers():
    """The headline: captured, phase-robust by a factor 4229.7 (audit 45)."""
    binary, traj, meta = golden("capture_default")
    result = classify(binary, traj, _outbound(meta))
    assert result.captured and result.phase_robust
    assert result.E_orb_out == pytest.approx(-6.476418381787252e-05, rel=1e-14)
    assert result.endpoint_bound == pytest.approx(1.531166599049897e-08, rel=1e-13)
    assert result.phase_ratio == pytest.approx(4229.7, abs=0.05)
    assert result.e_out == pytest.approx(0.9967999201834986, rel=1e-13)
    assert result.a_out / binary.radii[0] == pytest.approx(938.3171959513329, rel=1e-13)
    assert "robust to every endpoint mode phase" in result.reason
    assert "YES" in result.summary()


@pytest.mark.parametrize("case", ["capture_rp3p5", "capture_v20"])
def test_escapes_say_why(case):
    binary, traj, meta = golden(case)
    result = classify(binary, traj, _outbound(meta))
    assert not result.captured and not result.phase_robust
    assert result.E_orb_out > 0 and "escape" in result.reason
    assert np.isnan(result.a_out) and np.isnan(result.period_out)
    assert "outgoing_osculating_e" not in result.metadata(binary)


@pytest.mark.parametrize("case", ["capture_default", "capture_unequal"])
def test_point_mass_controls_never_capture(case):
    """Without modes the orbit is Kepler: E_orb is conserved, B_out = 0."""
    _, _, coupled = golden(case)
    binary, traj, meta = golden(case + "__control")
    result = classify(binary, traj, _outbound(meta, coupled))
    assert not result.captured and "escape" in result.reason
    assert result.endpoint_bound == 0.0 and np.all(result.E_modes_out == 0)
    assert result.E_orb_out == pytest.approx(result.E_orb_in, rel=1e-12)


@pytest.mark.parametrize("case", CAPTURE_CASES)
def test_phase_bound_dominates_the_interaction_everywhere(case):
    r""":math:`|E_{\rm int}|\le B(R, E_{{\rm modes},A})` at every saved sample (Cauchy--Schwarz)."""
    binary, traj, _ = golden(case)
    E = energies(binary, traj)
    r = traj.separation
    bound = np.array([outbound_bound(binary, r[i], E.E_modes[:, i]) for i in range(traj.N)])
    assert np.all(np.abs(E.E_int) <= bound * (1 + 1e-12) + 1e-30)
    assert np.max(np.abs(E.E_int[1:]) / bound[1:]) > 0.1


# ----------------------------------------------------------------------
# branches the goldens do not reach
# ----------------------------------------------------------------------
def test_contact_is_an_outcome_not_an_error():
    binary, traj, meta = golden("contact_infall")
    result = classify(binary, traj, 10 * binary.contact_radius)
    assert result.termination == "contact" and not result.captured
    assert not result.reached_outbound and not result.phase_robust
    assert "touched" in result.reason


def test_time_limit_is_not_a_capture_even_when_bound():
    binary, traj, meta = golden("capture_default", termination="time_limit")
    result = classify(binary, traj, 2 * _outbound(meta))
    assert result.E_orb_out < 0 and result.margin > 0
    assert not result.captured and not result.phase_robust
    assert "time limit" in result.reason


def _two_point_masses():
    return Binary(TidalBody.point_mass("a", 1.0, 0.1), TidalBody.point_mass("b", 0.5, 0.1))


def _state_with_energy(binary: Binary, r: float, E_orb: float) -> np.ndarray:
    v = np.sqrt(2 * (E_orb + binary.masses[0] * binary.masses[1] / r) / binary.mu)
    return binary.layout.pack(np.array([r, 0.0, 0.0]), np.array([0.3 * v, 0.9539392014169457 * v,
                                                                 0.0]),
                              np.zeros((0, 5)), np.zeros((0, 5)))


def test_negative_energy_inside_the_margin_is_not_resolved():
    """E_orb_out < 0 but smaller than 10 max|dH|: no label."""
    binary = _two_point_masses()
    y = np.stack([_state_with_energy(binary, 20.0, +1e-12),
                  _state_with_energy(binary, 30.0, -1e-13)], axis=1)
    traj = Trajectory(np.array([0.0, 1.0]), y, binary.layout, "outbound_radius",
                      Events.empty(binary.layout.size))
    result = classify(binary, traj, 30.0)
    assert result.E_orb_out < 0 < result.energy_error
    assert result.margin < 0 and not result.captured
    assert "not resolved" in result.reason
    assert result.period_out > 0


def test_meaningless_requests_raise():
    binary, traj, meta = golden("capture_default")
    R_out = _outbound(meta)
    with pytest.raises(ValueError, match="backreaction"):
        classify(Binary(binary.body1, binary.body2, backreaction=False), traj, R_out)
    with pytest.raises(ValueError, match="outside contact"):
        classify(binary, traj, 0.5 * binary.contact_radius)
    with pytest.raises(ValueError, match="outside contact"):
        classify(binary, traj, float("nan"))
    with pytest.raises(ValueError, match="not at the requested"):
        classify(binary, traj, 1.01 * R_out)
    with pytest.raises(ValueError, match="none recorded"):
        classify(binary, traj)
    with pytest.raises(TypeError):
        classify(binary, traj.y, R_out)
    with pytest.raises(ValueError, match="non-negative"):
        outbound_bound(binary, R_out, [-1.0, 0.0])


def test_outbound_radius_defaults_to_the_recorded_one():
    """``evolve`` records the outbound radius in ``traj.solver``; classify reads it."""
    binary, traj, meta = golden("capture_default")
    R_out = _outbound(meta)
    recorded = Trajectory(traj.t, traj.y, traj.layout, traj.termination, traj.pericentres,
                          solver={"outbound_radius": R_out})
    assert classify(binary, recorded).margin == classify(binary, traj, R_out).margin
    with pytest.raises(ValueError, match="integrated with"):
        classify(binary, recorded, 0.5 * R_out)

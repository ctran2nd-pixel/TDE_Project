r"""Assemble the nonlinear couplings of one body from its stellar model (THEORY.md II.8-II.11).

:func:`build_couplings` runs the whole chain for a :class:`TidalBody` made with
:meth:`TidalBody.from_star`:

1. canonical mode functions and their derivatives (:mod:`.profiles`);
2. Hermite-refined radial quadrature (:mod:`.radial`), with :math:`\Gamma_1'` from
   the MESA runs (:mod:`.eos`) unless ``eos="fixed_gamma"``;
3. the Galerkin self-gravity (:mod:`.poisson`) and the second-order gate
   (:mod:`.second_order`), recorded per mode in the provenance;
4. :math:`\beta`, the cubic :math:`k` and, only with an explicit EOS closure,
   the direct retained-:math:`\ell=2` canonical quartic :math:`(a,b)`, each as
   a sum of named parts:

   ``pressure`` (internal energy at fixed :math:`\Gamma_1`), ``eos1``/``eos2`` (the terms
   linear in :math:`\Gamma_1'`, :math:`\Gamma_1''`), ``gravity`` (background gravity
   minus pressure work), ``gravity_drho`` (its terms containing :math:`\rho_0'`),
   ``self_gravity`` (:math:`W[\delta\rho]`).  The experimental static-flow
   elimination in :mod:`.elimination` is intentionally not assembled here:
   its induced quadrupole and external-field terms have not been derived.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ..couplings import Couplings, body_fingerprint
from . import local, poisson
from .eos import mesa_dgamma1
from .profiles import _sha256, mode_derivatives, mode_functions
from .quadrupole import beta
from .radial import refine
from .second_order import mode_gate


DEFAULT_GATE_FUNCTIONAL_TOL = 1e-3
DEFAULT_GATE_VARIATIONAL_TOL = 1e-3
QUARTIC_CLOSURES = ("fixed_gamma", "mesa_d2gamma1_zero", "mesa_supplied_d2gamma1")


class ModeGateError(ValueError):
    """The input modes do not reproduce their quadratic Hamiltonian accurately enough."""


#: The repository's canonical MESA models; each ``<star>/pulse_extras.dat`` is
#: the EOS table that belongs to the GYRE model of the same name.
MESA_MODEL_DIR = Path(__file__).resolve().parents[3] / "mesa" / "mams" / "models"


def _default_eos_path(body) -> str:
    """Repository MESA table ``mesa/mams/models/<star>/pulse_extras.dat``."""
    if body.star is None:
        raise ValueError("MESA EOS matching needs a star-backed body")
    return str(MESA_MODEL_DIR / body.name / "pulse_extras.dat")


def _d2_record(d2gamma1) -> dict | None:
    if d2gamma1 is None:
        return None
    if np.iscomplexobj(d2gamma1):
        raise ValueError("d2gamma1 must be real")
    a = np.ascontiguousarray(np.asarray(d2gamma1, dtype="<f8"))
    return {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def matching_request(body, *, order: int = 3, eos: str = "mesa", eos_path: str | None = None,
                     drho: str = "gyre", points: int = 4, stride: int = 3, degree: int = 5,
                     d2gamma1=None, quartic_closure: str | None = None,
                     gate_functional_tol: float = DEFAULT_GATE_FUNCTIONAL_TOL,
                     gate_variational_tol: float = DEFAULT_GATE_VARIATIONAL_TOL,
                     eliminate: bool = False, margin: float = 2.0) -> dict:
    """JSON-able cache identity for a coefficient construction request.

    It includes every numerical/closure choice and the input EOS hash.  GYRE
    detail hashes live separately in the finished coupling provenance and are
    checked before a pipeline reuses a cache.
    """
    selected = None
    if eos == "mesa":
        selected = os.path.abspath(os.path.expanduser(eos_path or _default_eos_path(body)))
    return {"schema": "bintides.matching/3", "order": int(order), "eos": eos,
            # The path is retained in the finished provenance; cache identity
            # uses content so copied input trees remain reusable.
            "eos_sha256": None if selected is None or not os.path.isfile(selected)
            else _sha256(selected), "drho": drho,
            "quadrature": {"scheme": "gauss", "points_per_interval": int(points)},
            "poisson": {"knot_stride": int(stride), "degree": int(degree)},
            "d2gamma1": _d2_record(d2gamma1), "quartic_closure": quartic_closure,
            "gate": {"functional_tol": float(gate_functional_tol),
                     "variational_tol": float(gate_variational_tol)},
            "eliminate": bool(eliminate)}


def _check_gate(gate, functional_tol: float, variational_tol: float) -> None:
    if not (np.isfinite(functional_tol) and functional_tol > 0
            and np.isfinite(variational_tol) and variational_tol > 0):
        raise ValueError("gate tolerances must be finite and positive")
    if np.all(gate.passed(functional_tol, variational_tol)):
        return
    raise ModeGateError(
        "second-order mode gate failed: require |functional error| and max off-diagonal "
        f"<= {functional_tol:.3e}, |variational error| <= {variational_tol:.3e}.\n"
        "Use only an explicit, recorded tolerance override for exploratory matching; "
        "do not treat this stellar background/mode set as self-consistent at the default gate.\n"
        + gate.table())


def build_couplings(body, order: int = 3, eos: str = "mesa", eos_path: str | None = None,
                    drho: str = "gyre", points: int = 4, stride: int = 3, degree: int = 5,
                    d2gamma1=None, quartic_closure: str | None = None, eliminate: bool = False,
                    margin: float = 2.0, gate_functional_tol: float = DEFAULT_GATE_FUNCTIONAL_TOL,
                    gate_variational_tol: float = DEFAULT_GATE_VARIATIONAL_TOL,
                    verbose: bool = False):
    r"""Build conservative retained-:math:`\ell=2` couplings and return ``(Couplings, GateReport)``.

    The canonical default is the supported cubic extension.  ``order=4`` is
    opt-in and requires a named EOS closure because the supplied MESA tables
    have :math:`\Gamma_1'` but no :math:`\Gamma_1''`.  No default silently
    substitutes the latter by zero.
    """
    if order not in (3, 4):
        raise ValueError("order must be 3 (cubic model) or 4 (cubic + quartic)")
    if eliminate:
        raise NotImplementedError(
            "eliminate=True is not a supported Hamiltonian closure: eliminating the fast "
            "second-order flow also induces a quadratic quadrupole (linear in that flow) and external-field terms, "
            "which are not implemented. matching.elimination remains an experimental "
            "intrinsic-V4 diagnostic only.")
    if order == 3 and quartic_closure is not None:
        raise ValueError("quartic_closure applies only to order=4; use order=3 for the supported cubic model")
    if order == 3 and d2gamma1 is not None:
        raise ValueError("d2gamma1 applies only to order=4 with mesa_supplied_d2gamma1")
    if order == 4 and quartic_closure not in QUARTIC_CLOSURES:
        raise ValueError("order=4 requires an explicit quartic_closure: " + ", ".join(QUARTIC_CLOSURES))
    if eos not in ("mesa", "fixed_gamma"):
        raise ValueError(f"unknown eos choice {eos!r}")
    if quartic_closure == "fixed_gamma" and eos != "fixed_gamma":
        raise ValueError("quartic_closure='fixed_gamma' requires eos='fixed_gamma'")
    if quartic_closure in ("mesa_d2gamma1_zero", "mesa_supplied_d2gamma1") and eos != "mesa":
        raise ValueError(f"quartic_closure={quartic_closure!r} requires eos='mesa'")
    if quartic_closure == "mesa_d2gamma1_zero" and d2gamma1 is not None:
        raise ValueError("mesa_d2gamma1_zero declares d2gamma1 absent; use mesa_supplied_d2gamma1")
    if quartic_closure == "mesa_supplied_d2gamma1" and d2gamma1 is None:
        raise ValueError("mesa_supplied_d2gamma1 requires d2gamma1 on the GYRE grid")
    if d2gamma1 is not None and np.iscomplexobj(d2gamma1):
        raise ValueError("d2gamma1 must be real")
    if eos == "fixed_gamma" and d2gamma1 is not None:
        raise ValueError("fixed_gamma has no supplied EOS derivatives")
    clock = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - clock:7.1f}s] {msg}", flush=True)

    request = matching_request(body, order=order, eos=eos, eos_path=eos_path, drho=drho, points=points,
                               stride=stride, degree=degree, d2gamma1=d2gamma1,
                               quartic_closure=quartic_closure, eliminate=eliminate, margin=margin,
                               gate_functional_tol=gate_functional_tol,
                               gate_variational_tol=gate_variational_tol)
    modes = mode_functions(body)
    derivs = mode_derivatives(modes)
    provenance = {"sources": dict(modes.background.sources), "order": order, "drho": drho,
                  "quadrature": {"scheme": "gauss", "points_per_interval": points},
                  "poisson": {"knot_stride": stride, "degree": degree},
                  "angular_degree": local.ANGULAR_DEGREE, "matching_request": request}
    if eos == "mesa":
        resolved_eos_path = os.path.abspath(os.path.expanduser(eos_path or _default_eos_path(body)))
        dgamma1, record = mesa_dgamma1(modes, path=resolved_eos_path)
        eos_record = {"dgamma1": record}
        if quartic_closure == "mesa_d2gamma1_zero":
            eos_record.update(closure=quartic_closure,
                              d2gamma1="explicit zero closure; MESA input has no Gamma1''")
        elif quartic_closure == "mesa_supplied_d2gamma1":
            d2 = np.asarray(d2gamma1, dtype=float)
            if d2.shape != modes.background.x.shape or not np.all(np.isfinite(d2)):
                raise ValueError("d2gamma1 must be finite with shape equal to the GYRE background grid")
            eos_record.update(closure=quartic_closure, d2gamma1=request["d2gamma1"])
        else:
            eos_record["d2gamma1"] = "not used by cubic model"
        provenance["eos"] = eos_record
    else:
        dgamma1 = None
        provenance["eos"] = {"closure": "fixed_gamma", "dgamma1": "zero (fixed Gamma1 per element)",
                             "d2gamma1": "zero" if order == 4 else "not used by cubic model"}
    data = refine(modes, derivs, "gauss", points, drho=drho, dgamma1=dgamma1, d2gamma1=d2gamma1)
    sol = poisson.solve_gravity(data, poisson.spline_space(modes.background.r, stride, degree))
    say("profiles, quadrature and Poisson solve")
    gate = mode_gate(modes, derivs, data, sol)
    provenance["gate"] = {"n_pg": gate.n_pg.tolist(), "functional_error": gate.functional_error.tolist(),
                          "variational_error": gate.variational_error.tolist(),
                          "predicted_mismatch": gate.predicted_mismatch.tolist(),
                          "offdiagonal_error": gate.offdiagonal_error.tolist(),
                          "functional_tol": gate_functional_tol,
                          "variational_tol": gate_variational_tol, "passed": True}
    _check_gate(gate, gate_functional_tol, gate_variational_tol)
    say("second-order gate")

    parts = {}
    k3 = local.local_couplings(3, data)
    k3["self_gravity"] = poisson.gravity_couplings(3, data, sol)
    for name, k in k3.items():
        parts.setdefault(name, {})["kappa"] = k
    say("cubic couplings")
    if order == 4:
        q4 = local.local_couplings(4, data)
        q4["self_gravity"] = poisson.gravity_couplings(4, data, sol)
        for name, (a, b) in q4.items():
            parts.setdefault(name, {}).update(quartic_a=a, quartic_b=b)
        say("quartic couplings")
    n = body.n_modes
    for entries in parts.values():                      # every part carries every coefficient
        entries.setdefault("kappa", np.zeros((n,) * 3))
        if order == 4:
            entries.setdefault("quartic_a", np.zeros((n,) * 4))
            entries.setdefault("quartic_b", np.zeros((n,) * 4))
    kappa = sum(e["kappa"] for e in parts.values())
    qa = qb = None
    if order == 4:                      # every part is canonical, so their sum is (to rounding)
        qa = sum(e["quartic_a"] for e in parts.values())
        qb = sum(e["quartic_b"] for e in parts.values())
    couplings = Couplings(n_pg=body.n_pg, fingerprint=body_fingerprint(body), beta=beta(data),
                          kappa=kappa, quartic_a=qa, quartic_b=qb, parts=parts, provenance=provenance)
    say("done")
    return couplings, gate

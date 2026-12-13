"""Post-process the omitted QQ interaction on the saved leading-order solution.

No altered orbit or mode response is integrated. Units are G=Msun=Rsun=1.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "PerTDE-binary"


def qq_potential(R, Q):
    r = np.linalg.norm(R, axis=-1)
    n = R / r[..., None]
    Qn = np.einsum("tAij,tj->tAi", Q, n)
    Qnn = np.einsum("ti,tAi->tA", n, Qn)
    terms = (105 * Qnn[:, 0] * Qnn[:, 1]
             - 60 * np.sum(Qn[:, 0] * Qn[:, 1], axis=-1)
             + 6 * np.sum(Q[:, 0] * Q[:, 1], axis=(-2, -1)))
    return -terms / (4 * r**5)


def qq_force_fd(R, Q, relative_step):
    h = relative_step * np.linalg.norm(R, axis=-1)
    F = np.empty_like(R)
    for j in range(3):
        dR = np.zeros_like(R)
        dR[:, j] = h
        F[:, j] = -(qq_potential(R + dR, Q) - qq_potential(R - dR, Q)) / (2*h)
    return F


def examine(case):
    with np.load(ROOT / "results" / f"{case}.npz") as saved:
        R = saved["y"][:3].T
        Q = saved["diag_quadrupoles"]
        r = np.linalg.norm(R, axis=-1)
        n = R / r[:, None]
        Umq = saved["diag_E_interaction"]
        Eout = float(saved["diag_E_orb"][-1])
        t = saved["t"]
    meta = json.loads((ROOT / "results" / f"{case}.json").read_text())
    mass = np.asarray(meta["masses_msun"])
    Uqq = qq_potential(R, Q)
    Qw = mass[1] * Q[:, 0] + mass[0] * Q[:, 1]
    Qwn = np.einsum("tij,tj->ti", Qw, n)
    Fmq = 3 / r[:, None]**4 * (Qwn - 2.5*np.sum(Qwn*n, axis=-1)[:, None]*n)
    Fqq = qq_force_fd(R, Q, 1e-5)
    Fqq_fine = qq_force_fd(R, Q, 1e-6)
    fqq = np.linalg.norm(Fqq_fine, axis=-1)
    fmq = np.linalg.norm(Fmq, axis=-1)
    ip = int(np.argmin(r))
    iuq = int(np.argmax(np.abs(Uqq)))
    ium = int(np.argmax(np.abs(Umq)))
    ifq = int(np.argmax(fqq))
    out = {
        "case": case,
        "units": "G=Msun=Rsun=1",
        "interpretation": "Omitted terms evaluated on saved MQ solution. No QQ feedback simulated.",
        "sample_count": len(t),
        "nearest_sample_to_deepest_pericenter": {
            "index": ip,
            "time_code": float(t[ip]),
            "time_seconds": float(t[ip]*meta["time_unit_seconds"]),
            "separation_rsun": float(r[ip]),
            "nearest_event_pericenter_rsun": float(min(meta["pericenter_radii_rsun"])),
            "U_QQ": float(Uqq[ip]),
            "U_MQ": float(Umq[ip]),
            "force_QQ_norm": float(fqq[ip]),
            "force_MQ_norm": float(fmq[ip]),
            "force_Newton_norm": float(np.prod(mass)/r[ip]**2),
            "force_QQ_over_MQ": float(fqq[ip]/fmq[ip]),
        },
        "max_abs_U_QQ": float(np.max(np.abs(Uqq))),
        "max_abs_U_MQ": float(np.max(np.abs(Umq))),
        "max_abs_U_QQ_over_max_abs_U_MQ": float(np.max(np.abs(Uqq))/np.max(np.abs(Umq))),
        "U_MQ_at_peak_abs_U_QQ": float(Umq[iuq]),
        "U_QQ_at_peak_abs_U_MQ": float(Uqq[ium]),
        "max_force_QQ_norm": float(np.max(fqq)),
        "max_force_MQ_norm": float(np.max(fmq)),
        "max_force_QQ_over_max_force_MQ": float(np.max(fqq)/np.max(fmq)),
        "force_MQ_norm_at_peak_force_QQ": float(fmq[ifq]),
        "force_fd_1e5_vs_1e6_max_absolute_difference": float(np.max(np.linalg.norm(Fqq-Fqq_fine, axis=-1))),
        "force_fd_difference_over_peak_QQ_force": float(np.max(np.linalg.norm(Fqq-Fqq_fine, axis=-1))/np.max(fqq)),
        "outgoing_or_final_orbital_energy": Eout,
        "max_abs_U_QQ_over_final_binding_magnitude": float(np.max(np.abs(Uqq))/abs(Eout)),
        "final_U_QQ": float(Uqq[-1]),
        "final_U_MQ": float(Umq[-1]),
    }
    return out


if __name__ == "__main__":
    result = {case: examine(case) for case in ("binary", "capture")}
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

"""Independent fixed-Cartesian tidal derivative and exchange-law audit."""
from pathlib import Path
import dataclasses
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BinaryTideCalculator, Star


def field(R, mass):
    r = np.linalg.norm(R)
    return mass * (np.eye(3) / r**3 - 3 * np.outer(R, R) / r**5)


def field_dot(R, V, mass):
    r = np.linalg.norm(R)
    rv = np.dot(R, V)
    return mass * (-3 * rv * np.eye(3) / r**5
                   - 3 * (np.outer(V, R) + np.outer(R, V)) / r**5
                   + 15 * rv * np.outer(R, R) / r**7)


def project(E):
    return np.array([(-E[0, 0] - E[1, 1] + 2 * E[2, 2]) / np.sqrt(6),
                     (E[0, 0] - E[1, 1]) / np.sqrt(2),
                     np.sqrt(2) * E[0, 1], np.sqrt(2) * E[0, 2],
                     np.sqrt(2) * E[1, 2]])


def expand(a):
    return np.array([[-a[0] / np.sqrt(6) + a[1] / np.sqrt(2),
                      a[2] / np.sqrt(2), a[3] / np.sqrt(2)],
                     [a[2] / np.sqrt(2),
                      -a[0] / np.sqrt(6) - a[1] / np.sqrt(2),
                      a[4] / np.sqrt(2)],
                     [a[3] / np.sqrt(2), a[4] / np.sqrt(2),
                      2 * a[0] / np.sqrt(6)]])


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def audit():
    rng = np.random.default_rng(4646)
    source = Star.load("MAMS0p15Msun", modes="all")
    records = []
    for case in range(240):
        m1, m2 = 10**rng.uniform(-1.5, 1.0, 2)
        stars = [dataclasses.replace(source, mass=m1),
                 dataclasses.replace(source, mass=m2)]
        calc = BinaryTideCalculator(*stars)
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        t = rng.normal(size=3)
        t -= np.dot(t, n) * n
        t /= np.linalg.norm(t)
        r = 10**rng.uniform(np.log10(1.5 * calc.contact_radius), 1.5)
        speed = np.sqrt((m1 + m2) / r) * 10**rng.uniform(-1, 1)
        kind = ["general", "radial", "tangential"][case % 3]
        if kind == "radial":
            V = speed * rng.choice([-1, 1]) * n
        elif kind == "tangential":
            V = speed * t
        else:
            V = speed * (rng.normal() * n + rng.normal() * t)
        R = r * n
        y = calc.initial_state(R, V, "adiabatic")
        _, _, u, p = calc.unpack(y)
        u, p = u.copy(), p.copy()
        h = 0.0003 * r / np.linalg.norm(V)
        fields = [field(R, m2), field(R, m1)]
        derivs = [field_dot(R, V, m2), field_dot(R, V, m1)]
        fd = [(field(R - 2*h*V, m) - 8*field(R - h*V, m)
               + 8*field(R + h*V, m) - field(R + 2*h*V, m)) / (12*h)
              for m in [m2, m1]]
        expected_u = np.stack([-c * project(fields[owner]) / (2*w*w)
                               for owner, c, w in zip(calc.owner, calc.c, calc.omega)])
        expected_p = np.stack([-c * project(derivs[owner]) / (2*w*w)
                               for owner, c, w in zip(calc.owner, calc.c, calc.omega)])

        # Independent exchange test at arbitrary canonical mode coordinates.
        # Making tides appreciable avoids cancellation of tiny tidal work
        # against the point-mass orbital power in the actual RHS.
        u_test = rng.normal(size=u.shape) * np.maximum(abs(expected_u), 1e-5)
        p_test = rng.normal(size=p.shape) * np.maximum(abs(expected_p), 1e-4)
        y[6:6+calc.n_coords] = u_test.ravel()
        y[6+calc.n_coords:] = p_test.ravel()
        derivative = calc.rhs(0, y)
        _, acceleration, udot, pdot = calc.unpack(derivative)
        Q = [expand(np.sum(calc.c[calc.owner == A, None]
                           * u_test[calc.owner == A], axis=0)) for A in [0, 1]]
        Qdot = [expand(np.sum(calc.c[calc.owner == A, None]
                              * udot[calc.owner == A], axis=0)) for A in [0, 1]]
        orb_actual = calc.mu * np.dot(V, acceleration) + m1*m2*np.dot(R, V)/r**3
        orb_expected = -0.5 * sum(np.sum(Q[A] * derivs[A]) for A in [0, 1])
        mode_actual = np.sum(p_test * (pdot + calc.omega[:, None]**2 * u_test))
        mode_expected = -0.5 * sum(np.sum(Qdot[A] * fields[A]) for A in [0, 1])
        int_dot = 0.5 * sum(np.sum(Qdot[A] * fields[A])
                            + np.sum(Q[A] * derivs[A]) for A in [0, 1])
        exchange_scale = max(abs(orb_expected), abs(mode_expected), 1e-300)
        direct_scale = abs(calc.mu * np.dot(V, acceleration)) + abs(m1*m2*np.dot(R, V)/r**3)
        # Report absolute error normalized to exchange, plus subtraction
        # condition number so weak-work roundoff cannot be mistaken for physics.
        record = dict(case=case, kind=kind, mass_ratio=m2/m1,
                      u_relative=relative(u, expected_u),
                      p_relative=relative(p, expected_p),
                      fd_relative=max(relative(fd[A], derivs[A]) for A in [0, 1]),
                      orbit_work_relative=abs(orb_actual-orb_expected)/exchange_scale,
                      mode_work_relative=abs(mode_actual-mode_expected)/exchange_scale,
                      energy_sum_relative=abs(orb_actual+mode_actual+int_dot)/exchange_scale,
                      orbit_subtraction_condition=direct_scale/exchange_scale)
        if kind == "radial":
            radial_expected = -3 * np.dot(n, V) / r * fields[0]
            record["radial_identity_relative"] = relative(derivs[0], radial_expected)
        if kind == "tangential":
            omega = np.cross(R, V) / r**2
            W = np.array([[0, -omega[2], omega[1]],
                          [omega[2], 0, -omega[0]],
                          [-omega[1], omega[0], 0]])
            record["rotation_identity_relative"] = relative(derivs[0], W@fields[0]-fields[0]@W)
            record["nonzero_tangential_derivative"] = float(np.linalg.norm(derivs[0]))
        records.append(record)
    maxima = {name: max(r[name] for r in records if name in r)
              for name in ["u_relative", "p_relative", "fd_relative", "orbit_work_relative",
                           "mode_work_relative", "energy_sum_relative", "orbit_subtraction_condition",
                           "radial_identity_relative", "rotation_identity_relative"]}
    component_min_support = []
    for a in range(5):
        # Additional explicit orientation and generic velocity ensures every
        # component is exercised, unlike planar-only examples.
        R, V = np.array([2., 3., 5.]), np.array([0.3, -0.7, 0.8])
        component_min_support.append(float(project(field_dot(R, V, 1.))[a]))
    assert maxima["u_relative"] < 2e-14
    assert maxima["p_relative"] < 2e-14
    assert maxima["fd_relative"] < 2e-10
    assert maxima["orbit_work_relative"] < 1e-8
    assert maxima["mode_work_relative"] < 1e-8
    assert maxima["energy_sum_relative"] < 1e-8
    assert maxima["radial_identity_relative"] < 2e-14
    assert maxima["rotation_identity_relative"] < 2e-14
    assert min(abs(np.asarray(component_min_support))) > 1e-8
    output = dict(cases=len(records), cases_per_velocity_type=80,
                  mass_ratio_min=min(r["mass_ratio"] for r in records),
                  mass_ratio_max=max(r["mass_ratio"] for r in records),
                  maxima=maxima, explicit_all_five_components=component_min_support,
                  passed=True, records=records)
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    audit()

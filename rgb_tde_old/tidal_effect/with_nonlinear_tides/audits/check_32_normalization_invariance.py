"""Independent signed radial-eigenfunction normalization check."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in (HERE.parent, HERE.parent / "PerTDE-binary", HERE)
               if (p / "binary_tides.py").exists())
sys.path.insert(0, str(PROJECT))
from binary_tides import Star, BinaryTideCalculator, BASIS


def error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    absolute = float(np.max(np.abs(a-b))) if a.size else 0.0
    scale = max(float(np.max(np.abs(a))) if a.size else 0.0,
                float(np.max(np.abs(b))) if b.size else 0.0, 1e-300)
    return {"absolute": absolute, "relative_to_max": absolute/scale}


def rescale(star, factors):
    return replace(star, N=factors**2 * star.N, D=factors * star.D,
                   xi_r=factors[:, None] * star.xi_r,
                   xi_h=factors[:, None] * star.xi_h)


def transform_state(calc, stars, factors, y):
    # At D=0 the fixed sign(0)=+1 leaves the eigenfunction sign gauge
    # in the canonical amplitude. The paired amplitude and momentum flip.
    out = y.copy()
    transform = np.concatenate([np.where(s.D == 0, np.sign(a), 1.)
                                for s, a in zip(stars, factors)])
    out[6:6+calc.n_coords] *= np.repeat(transform, 5)[:, None]
    out[6+calc.n_coords:] *= np.repeat(transform, 5)[:, None]
    return out


def physical_displacement(calc, y):
    # Reconstruct the vector at arbitrary radii and directions, separately
    # from the solver's surface diagnostics.
    generator = np.random.default_rng(72194)
    directions = generator.normal(size=(101, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    u = y[6:6+calc.n_coords].T.reshape(y.shape[1], calc.n_modes, 5)
    outputs = []
    for a, star in enumerate(calc.stars):
        norm = np.sqrt(8*np.pi/15 * star.mass * star.radius**2 * star.N)
        q = u[:, calc.owner == a] * (np.where(star.D < 0, -1., 1.)/norm)[None, :, None]
        indices = np.linspace(0, len(star.r)-1, 5).astype(int)
        radial = np.einsum("tka,kx,aij->txij", q, star.xi_r[:, indices], BASIS)
        horizontal = np.einsum("tka,kx,aij->txij", q, star.xi_h[:, indices], BASIS)
        rn = np.einsum("txij,dj->txdi", radial, directions)
        hn = np.einsum("txij,dj->txdi", horizontal, directions)
        rnn = np.einsum("txdi,di->txd", rn, directions)
        hnn = np.einsum("txdi,di->txd", hn, directions)
        outputs.append(star.radius*(rnn[..., None]*directions
                                   + 2*(hn-hnn[..., None]*directions)))
    return np.stack(outputs)


def check(stars, factors):
    calc = BinaryTideCalculator(*stars)
    scaled = BinaryTideCalculator(*(rescale(s, a) for s, a in zip(stars, factors)))
    rng = np.random.default_rng(31664)
    y = np.zeros((calc.size, 9))
    y[:3] = rng.normal(size=(3, 9))
    y[:3] *= (3.4*calc.contact_radius / np.linalg.norm(y[:3], axis=0))[None, :]
    y[3:6] = rng.normal(size=(3, 9))*0.03
    y[6:6+calc.n_coords] = rng.normal(size=(calc.n_coords, 9))*1e-5
    y[6+calc.n_coords:] = rng.normal(size=(calc.n_coords, 9))*np.repeat(calc.omega, 5)[:, None]*1e-5
    ys = transform_state(calc, stars, factors, y)
    rhs = np.column_stack([calc.rhs(t, y[:, t]) for t in range(9)])
    rhs_scaled = np.column_stack([scaled.rhs(t, ys[:, t]) for t in range(9)])
    diag, diag_scaled = calc.diagnostics(np.arange(9), y), scaled.diagnostics(np.arange(9), ys)
    result = {
        "n_modes": calc.n_modes,
        "coupling": error(calc.c, scaled.c),
        "lambda_static": error([s.lambda_static for s in stars],
                               [s.lambda_static for s in scaled.stars]),
        "rhs_covariance": error(transform_state(calc, stars, factors, rhs), rhs_scaled),
        "physical_displacement": error(physical_displacement(calc, y), physical_displacement(scaled, ys)),
        "diagnostics": {key: error(diag[key], diag_scaled[key]) for key in diag},
        "adiabatic_initial_state": error(calc.initial_state(y[:3, 0], y[3:6, 0], "adiabatic"),
                                         scaled.initial_state(y[:3, 0], y[3:6, 0], "adiabatic")),
    }
    checks = [result[k] for k in ("coupling", "lambda_static", "rhs_covariance",
                                  "physical_displacement", "adiabatic_initial_state")]
    checks.extend(result["diagnostics"].values())
    result["maximum_relative_error"] = max(x["relative_to_max"] for x in checks)
    result["passed"] = result["maximum_relative_error"] < 1e-12
    assert result["passed"]
    return result


if __name__ == "__main__":
    stars = [Star.load("MAMS0p15Msun"), Star.load("MAMS0p3Msun")]
    factors = [np.geomspace(1e-3, 1e3, len(s.omega)) * np.where(np.arange(len(s.omega)) % 2, -1., 1.)
               for s in stars]
    result = {"signed_normalization": check(stars, factors)}
    zero_stars = []
    for star in stars:
        d = star.D.copy()
        d[:2] = 0.
        zero_stars.append(replace(star, D=d))
    result["synthetic_zero_overlap_with_state_transform"] = check(zero_stars, factors)
    result["zero_overlap_note"] = ("At zero overlap a negative eigenfunction rescaling requires u,p -> -u,-p. "
                                    "Holding a freely excited zero-overlap canonical amplitude fixed is not the same physical state.")
    destination = HERE / "32_normalization_invariance.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: {k: value[k] for k in ("n_modes", "maximum_relative_error", "passed")}
                      for name, value in result.items() if isinstance(value, dict)}, indent=2))

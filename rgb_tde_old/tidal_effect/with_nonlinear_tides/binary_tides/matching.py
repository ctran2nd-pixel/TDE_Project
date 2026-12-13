"""Match leading nonlinear coefficients to a spherical stellar model.

The EOS derivative is dGamma1/dln(rho) at fixed material entropy and
composition. It cannot be replaced by a derivative along a stellar profile.
All inputs below use the existing code units G = M_sun = R_sun = 1.
"""

from pathlib import Path
import json

import numpy as np
from scipy.interpolate import PchipInterpolator

from .nonlinear import NonlinearCouplings
from .nonlinear_pressure import pressure_couplings
from .nonlinear_gravity import gravity_couplings


def canonical_eigenfunctions(star):
    """Physical displacement per canonical u, with unit-normalized Y_2m."""
    star.validate()
    phase = np.where(star.D < 0, -1.0, 1.0)
    factor = phase / np.sqrt(star.mass * star.N)
    return star.xi_r * factor[:, None], star.xi_h * factor[:, None]


def match_couplings(star, pressure, gamma1, dgamma1_dlnrho, *, provenance=""):
    """Return (couplings, components) from explicit thermodynamic inputs.

    Pressure, Gamma1 and its adiabatic derivative must be on star.r. The
    pressure matcher requires a strictly increasing, resolved radial grid.
    This function never infers missing nonlinear EOS information.
    """
    radial, horizontal = canonical_eigenfunctions(star)
    radius = star.radius * star.r
    if radius[0] != 0:
        raise ValueError("Resolve the stellar center explicitly (r=0) before combined pressure/gravity matching")
    kp = pressure_couplings(radius, pressure, gamma1, dgamma1_dlnrho, radial, horizontal)
    kg = gravity_couplings(radius, star.rho, radial, horizontal)
    coefficients = NonlinearCouplings.from_star(
        star, kp + kg, provenance=provenance
    )
    return coefficients, {"kappa_pressure": kp, "kappa_gravity": kg}


def load_thermodynamics(star, directory=None):
    """Read recovered MESA pressure/Gamma1, interpolating only smooth grids.

    The supplied format-101 MESA data contain no required third-order EOS
    derivative. The caller must supply one or select an explicit closure.
    Density interfaces require separately resolved matching and are rejected.
    """
    directory = Path(directory) if directory else Path(__file__).resolve().parents[1] / "data/thermodynamics"
    with np.load(directory / f"{star.name}.npz", allow_pickle=False) as data:
        if not np.isclose(float(data["mass"]), star.mass, rtol=1e-10, atol=0) or not np.isclose(float(data["radius"]), star.radius, rtol=1e-10, atol=0):
            raise ValueError("Thermodynamic data do not match the stellar mass/radius")
        x = data["r"]
        if np.any(np.diff(x) <= 0) or np.any(np.diff(star.r) <= 0):
            raise ValueError("Resolve radial interfaces before nonlinear pressure matching")
        if star.r[0] < x[0] - 1e-12 or star.r[-1] > x[-1] + 1e-8:
            raise ValueError("Thermodynamic radial grid does not cover the mode grid")
        target = np.clip(star.r, x[0], x[-1])
        pressure = PchipInterpolator(x, data["pressure"])(target)
        gamma1 = PchipInterpolator(x, data["gamma1"])(target)
        source_density = PchipInterpolator(x, data["rho"])(target)
        density_error = float(np.max(np.abs(source_density - star.rho) /
            np.maximum(np.abs(star.rho), np.max(star.rho)*1e-12)))
        if density_error > 0.01:
            raise ValueError("Thermodynamic density differs from the mode background by more than 1%; supply consistent profiles")
        provenance = {"thermodynamics_source": str(data["source"].item()),
                      "thermodynamics_sha256": str(data["source_sha256"].item()),
                      "interpolation": "shape-preserving cubic on normalized radius",
                      "maximum_scaled_density_mismatch": density_error,
                      "eos_adiabatic_derivative_in_source": False}
    return pressure, gamma1, provenance


def match_fixed_gamma_closure(star, thermodynamics_directory=None):
    """Explicit material-polytrope completion of the supplied linear EOS.

    Each element retains its background Gamma1 during compression, so
    p(rho,X)=p0(X)[rho/rho0(X)]**Gamma1(X). Gamma1 may vary across X, but its
    adiabatic density derivative is zero. This is a model assumption, not a
    nonlinear MESA EOS measurement.
    """
    pressure, gamma1, metadata = load_thermodynamics(star, thermodynamics_directory)
    metadata["eos_closure"] = "fixed Gamma1 for each material element: dGamma1/dlnrho|s,X = 0"
    metadata["calibration_status"] = "assumed nonlinear EOS completion of MESA linear data"
    return match_couplings(star, pressure, gamma1, np.zeros_like(gamma1),
                           provenance=json.dumps(metadata, sort_keys=True))

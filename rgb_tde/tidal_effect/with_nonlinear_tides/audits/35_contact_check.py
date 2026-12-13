"""Independent grid-integrated displacement and local no-contact audit."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "PerTDE-binary"
if not PACKAGE.exists():
    PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))
from binary_tides import Star, BinaryTideCalculator, BASIS, TIME_SI

s = Star.load()
calc = BinaryTideCalculator(s, s)
inner = s.radius**3 / s.mass * np.trapezoid(
    (s.rho * s.r**2)[None, None, :]
    * (s.xi_r[:, None, :] * s.xi_r[None, :, :]
       + 6 * s.xi_h[:, None, :] * s.xi_h[None, :, :]), s.r, axis=2)
norm = np.sqrt(8 * np.pi / 15 * s.mass * s.radius**2 * s.N)
correlation = inner / np.sqrt(s.N[:, None] * s.N[None, :])
result = {"max_numerical_mode_cross_correlation": float(np.max(np.abs(
    correlation - np.eye(len(s.N))))), "cases": {}}

for name in ("binary", "capture"):
    d = np.load(PACKAGE / "results" / f"{name}.npz")
    t, y = d["t"], d["y"]
    u = y[6:6+calc.n_coords].T.reshape(len(t), calc.n_modes, 5)[:, :len(s.omega)]
    q = u * (np.where(s.D < 0, -1., 1.) / norm)[None, :, None]
    direct = np.sqrt(8 * np.pi / 15 * np.einsum("tna,nm,tma->t", q, inner, q))
    canonical = d["diag_rms_displacement_fraction"][:, 0]
    radial = np.einsum("tna,n,aij->tij", q, s.xi_r[:, -1], BASIS)
    horizontal = np.einsum("tna,n,aij->tij", q, s.xi_h[:, -1], BASIS)
    bound = np.sqrt(np.max(abs(np.linalg.eigvalsh(radial)), axis=1)**2
                    + np.ptp(np.linalg.eigvalsh(horizontal), axis=1)**2)
    gap = d["diag_surface_enclosure_gap"]
    center = int(np.argmin(gap))
    lower, upper = max(0, center-4), min(len(t)-1, center+4)
    # This is a local dense numerical refinement, not a mathematical time bound.
    local = calc.run(y[:, lower], t[upper]-t[lower], samples=2001,
                     rtol=1e-12, atol=2e-15, max_step=.002)
    dense_gap = local.diagnostics["surface_enclosure_gap"]
    dense_center = int(np.argmin(dense_gap))
    result["cases"][name] = {
        "saved_sample_count": len(t),
        "saved_time_spacing_seconds": float(np.max(np.diff(t)) * TIME_SI),
        "peak_mode_energy_over_binding_per_star": float(d["diag_mode_binding_fraction"].max()),
        "peak_canonical_RMS_fraction": float(canonical.max()),
        "peak_grid_integrated_RMS_fraction": float(direct.max()),
        "relative_peak_RMS_difference": float((direct.max()-canonical.max()) / canonical.max()),
        "largest_absolute_RMS_difference": float(np.max(abs(direct-canonical))),
        "surface_upper_bound_reconstruction_residual": float(np.max(abs(
            bound-d["diag_surface_displacement_upper_bound"][:, 0]))),
        "peak_surface_bound_per_star": float(bound.max()),
        "minimum_saved_spherical_gap_Rsun": float(d["diag_separation"].min()-2*s.radius),
        "minimum_saved_enclosure_gap_Rsun": float(gap.min()),
        "minimum_saved_enclosure_gap_over_Rstar": float(gap.min()/s.radius),
        "local_dense_minimum_enclosure_gap_Rsun": float(dense_gap.min()),
        "local_dense_minimum_time_seconds": float((t[lower]+local.t[dense_center])*TIME_SI),
        "local_dense_window_seconds": [float(t[lower]*TIME_SI), float(t[upper]*TIME_SI)],
        "local_dense_spacing_seconds": float(np.max(np.diff(local.t))*TIME_SI),
        "local_dense_minimum_is_interior": bool(0 < dense_center < len(dense_gap)-1),
    }

(HERE / "35_contact_check.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))

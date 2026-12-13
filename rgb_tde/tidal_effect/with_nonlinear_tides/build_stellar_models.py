#!/usr/bin/env python3
"""Convert PerTDE GYRE/MESA outputs into portable, validated NumPy models.

Requires NumPy and h5py only. Running the simulations on the resulting .npz
files requires neither h5py, pygyre, nor astropy.

Stored units:
  mass_msun, radius_rsun: Msun and Rsun; dynamics use G=Msun=Rsun=1.
  omega: angular frequency in sqrt(G Msun / Rsun**3).
  r: dimensionless GYRE radial coordinate x = physical_radius / R_star.
  rho: density in Msun / Rsun**3 (NOT g/cm**3).
  xi_r, xi_h, N, D: dimensionless, retaining supplied GYRE normalization.
  U: positive binding coefficient |U_grav| / (G M_star**2 / R_star).
  gamma: original PerTDE mass-interpolated disruption diagnostic threshold.

Repeated radial points represent resolved density interfaces in these GYRE
models. They must remain in their original order during trapezoidal integration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

M_SUN_CGS = 1.988409870698051e33
R_SUN_CGS = 6.957e10
G_CGS = 6.67430e-8
ORIGINAL_GAMMA_M_SUN_CGS = 1.9884e33


def trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """NumPy 1.x / 2.x compatible trapezoidal quadrature."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x=x, axis=axis)
    return np.trapz(y, x=x, axis=axis)


def decode_gyre(value):
    """Decode GYRE HDF5 compound complex scalars or arrays."""
    value = np.asarray(value)
    if value.dtype.names and {"re", "im"}.issubset(value.dtype.names):
        return value["re"] + 1j * value["im"]
    return value


def read_gyre(path: Path) -> dict:
    """Read datasets and scalar root attributes without importing pygyre."""
    with h5py.File(path, "r") as handle:
        result = {key: decode_gyre(handle[key][()]) for key in handle}
        for key, value in handle.attrs.items():
            result[key] = decode_gyre(value)
    return result


def real_adiabatic(value, label: str) -> np.ndarray:
    """Reject nonadiabatic input rather than silently dropping imaginary parts."""
    value = np.asarray(value)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{label}: nonfinite values")
    if np.iscomplexobj(value):
        scale = max(1.0, float(np.max(np.abs(value.real))))
        if np.max(np.abs(value.imag)) > 1e-12 * scale:
            raise ValueError(f"{label}: complex nonadiabatic modes unsupported")
    return value.real.astype(float)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_star(star_dir: Path, gamma_table: np.ndarray, output: Path) -> dict:
    name = star_dir.name
    summary_path = star_dir / "summary.h5"
    mesa_path = star_dir / f"{name}.mesa"
    summary = read_gyre(summary_path)
    with mesa_path.open() as handle:
        header = handle.readline().split()
    if len(header) < 5 or int(header[4]) != 101:
        raise ValueError(f"{name}: expected supplied MESA format 101 header")
    mesa_mass, mesa_radius = float(header[1]), float(header[2])
    mass_cgs = float(np.ravel(summary.get("M_star", [mesa_mass]))[0])
    radius_cgs = float(np.ravel(summary.get("R_star", [mesa_radius]))[0])
    if mass_cgs <= 0 or radius_cgs <= 0:
        raise ValueError(f"{name}: nonpositive stellar mass/radius")
    if not np.isclose(mass_cgs, mesa_mass, rtol=1e-12, atol=0) or not np.isclose(
        radius_cgs, mesa_radius, rtol=1e-12, atol=0
    ):
        raise ValueError(f"{name}: MESA header and GYRE mass/radius disagree")
    for field, reference in [("M_star", mass_cgs), ("R_star", radius_cgs)]:
        if field in summary and not np.allclose(summary[field], reference, rtol=1e-12, atol=0):
            raise ValueError(f"{name}: inconsistent {field} across summary modes")
    n_pg = np.asarray(summary["n_pg"], dtype=int)
    ell = np.asarray(summary["l"], dtype=int)
    omega_hat = real_adiabatic(summary["omega"], f"{name} omega")
    if n_pg.ndim != 1 or ell.shape != n_pg.shape or omega_hat.shape != n_pg.shape:
        raise ValueError(f"{name}: invalid summary shapes")
    if len(np.unique(n_pg)) != len(n_pg) or not np.all(ell == 2) or not np.all(omega_hat > 0):
        raise ValueError(
            f"{name}: duplicate mode indices, nonquadrupolar modes, or nonpositive frequencies"
        )
    if np.count_nonzero(n_pg == 0) != 1:
        raise ValueError(f"{name}: expected exactly one f mode")
    units = summary["freq_units"].item()
    if isinstance(units, bytes):
        units = units.decode("ascii")
    if units != "CYC_PER_DAY":
        raise ValueError(f"{name}: expected CYC_PER_DAY frequency data, got {units!r}")
    freq = real_adiabatic(summary["freq"], f"{name} freq")
    expected_freq = omega_hat * np.sqrt(G_CGS * mass_cgs / radius_cgs**3) * 86400 / (2 * np.pi)
    if not np.allclose(freq, expected_freq, rtol=1e-10, atol=0):
        raise ValueError(f"{name}: angular-frequency/frequency/stellar-unit mismatch")

    reference = read_gyre(star_dir / "detail.l2.n+0.h5")
    r = real_adiabatic(reference["x"], f"{name} r")
    rho_cgs = real_adiabatic(reference["rho"], f"{name} rho")
    if r.ndim != 1 or len(r) < 2 or r.shape != rho_cgs.shape:
        raise ValueError(f"{name}: invalid structure shapes")
    if np.any(np.diff(r) < 0) or r[0] < 0 or r[-1] > 1 + 1e-8 or r[-1] < 0.99:
        raise ValueError(f"{name}: invalid or decreasing radial coordinates")
    if np.any(rho_cgs < 0):
        raise ValueError(f"{name}: negative density")
    c1 = real_adiabatic(reference["c_1"], f"{name} c_1")
    if np.any(c1 <= 0):
        raise ValueError(f"{name}: nonpositive c_1")
    enclosed_from_c1 = mass_cgs * r**3 / c1
    enclosed_mass = real_adiabatic(reference.get("M_r", enclosed_from_c1), f"{name} M_r")
    if not np.allclose(enclosed_mass, enclosed_from_c1, rtol=1e-10, atol=mass_cgs * 1e-15):
        raise ValueError(f"{name}: M_r and c_1 disagree")
    if np.any(np.diff(enclosed_mass) < -mass_cgs * 1e-12):
        raise ValueError(f"{name}: decreasing enclosed mass")
    if not np.isclose(enclosed_mass[-1], mass_cgs, rtol=1e-6, atol=0):
        raise ValueError(f"{name}: incomplete enclosed mass profile")

    eigen_r, eigen_h, source_files = [], [], [summary_path, mesa_path]
    for order, frequency in zip(n_pg, omega_hat):
        detail_path = star_dir / f"detail.l2.n{order:+d}.h5"
        detail = read_gyre(detail_path)
        source_files.append(detail_path)
        if int(detail["l"]) != 2 or int(detail["n_pg"]) != order:
            raise ValueError(f"{detail_path.name}: mode label mismatch")
        detail_frequency = float(real_adiabatic(detail["omega"], str(detail_path)))
        if not np.isclose(detail_frequency, frequency, rtol=1e-12, atol=0):
            raise ValueError(f"{detail_path.name}: summary/detail frequency mismatch")
        if not np.array_equal(detail["x"], r) or not np.array_equal(detail["rho"], rho_cgs):
            raise ValueError(f"{detail_path.name}: summary/detail radial structure mismatch")
        xr = real_adiabatic(detail["xi_r"], f"{detail_path.name} xi_r")
        xh = real_adiabatic(detail["xi_h"], f"{detail_path.name} xi_h")
        if xr.shape != r.shape or xh.shape != r.shape:
            raise ValueError(f"{detail_path.name}: eigenfunction grid mismatch")
        eigen_r.append(xr)
        eigen_h.append(xh)
    xi_r, xi_h = np.asarray(eigen_r), np.asarray(eigen_h)
    normalization = radius_cgs**3 / mass_cgs
    N = normalization * trapz(rho_cgs * r**2 * (xi_r**2 + 6 * xi_h**2), r, axis=1)
    D = normalization * trapz(rho_cgs * r**3 * (xi_r + 3 * xi_h), r, axis=1)
    if np.any(N <= 0) or not np.all(np.isfinite(N)) or not np.all(np.isfinite(D)):
        raise ValueError(f"{name}: invalid overlap integrals")
    # The supplied GYRE files use 4*pi*N=1; catch data or decoding errors.
    if not np.allclose(4 * np.pi * N, 1.0, rtol=1e-8, atol=0):
        raise ValueError(f"{name}: supplied GYRE mode normalization differs from 4*pi*N=1")
    U = float(4 * np.pi * radius_cgs**3 / mass_cgs**2 * trapz(r * rho_cgs * enclosed_mass, r))
    if not np.isfinite(U) or U <= 0:
        raise ValueError(f"{name}: invalid gravitational binding coefficient")
    integrated_mass_ratio = float(4 * np.pi * normalization * trapz(r**2 * rho_cgs, r))
    if abs(integrated_mass_ratio - 1) > 1e-3:
        raise ValueError(f"{name}: density mass integral deviates by more than 0.1%")

    mass_msun, radius_rsun = mass_cgs / M_SUN_CGS, radius_cgs / R_SUN_CGS
    omega = omega_hat * np.sqrt(mass_msun / radius_rsun**3)
    rho = rho_cgs * R_SUN_CGS**3 / M_SUN_CGS
    gamma_lookup_mass = mass_cgs / ORIGINAL_GAMMA_M_SUN_CGS
    gamma = float(np.interp(gamma_lookup_mass, gamma_table[:, 0], gamma_table[:, 1]))
    provenance = {
        str(path.relative_to(star_dir.parent.parent)): sha256(path) for path in source_files
    }
    source_digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    dest = output / f"{name}.npz"
    np.savez_compressed(
        dest,
        name=np.asarray(name),
        mass_msun=mass_msun,
        radius_rsun=radius_rsun,
        omega=omega,
        n_pg=n_pg,
        r=r,
        rho=rho,
        xi_r=xi_r,
        xi_h=xi_h,
        N=N,
        D=D,
        U=U,
        gamma=gamma,
        source_sha256=np.asarray(source_digest),
    )
    k2_modes = (8 * np.pi / 5) * D**2 / (N * omega_hat**2)
    return {
        "name": name,
        "file": dest.name,
        "mass_msun": mass_msun,
        "radius_rsun": radius_rsun,
        "n_modes": len(n_pg),
        "n_radial": len(r),
        "radial_interface_duplicates": int(np.count_nonzero(np.diff(r) == 0)),
        "mode_orders": n_pg.tolist(),
        "N_min": float(N.min()),
        "N_max": float(N.max()),
        "density_mass_integral_relative_error": integrated_mass_ratio - 1,
        "U": U,
        "gamma": gamma,
        "gamma_lookup_mass_msun_original": gamma_lookup_mass,
        "k2_sum": float(k2_modes.sum()),
        "k2_f": float(k2_modes[n_pg == 0].sum()),
        "mass_radius_source": (
            "summary.h5" if "M_star" in summary and "R_star" in summary else "MESA header"
        ),
        "enclosed_mass_source": "M_r" if "M_r" in reference else "M_star*x**3/c_1",
        "source_sha256": source_digest,
        "source_files_sha256": provenance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Original PerTDE root containing star-files/ and M-gamma.txt",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gamma_path = args.source / "M-gamma.txt"
    gamma_table = np.loadtxt(gamma_path)
    if (
        gamma_table.ndim != 2
        or gamma_table.shape[1] != 2
        or np.any(np.diff(gamma_table[:, 0]) <= 0)
    ):
        raise ValueError("M-gamma.txt must contain two columns and strictly increasing masses")
    records = []
    for star_dir in sorted((args.source / "star-files").iterdir()):
        if (star_dir / "summary.h5").is_file():
            record = convert_star(star_dir, gamma_table, args.output)
            records.append(record)
            print(
                f"{record['name']}: {record['n_modes']} modes, {record['n_radial']} radial points, k2={record['k2_sum']:.9g}"
            )
    if not records:
        raise ValueError("No stellar models found")
    manifest = {
        "format_version": 1,
        "units": {
            "dynamics": "G=Msun=Rsun=1",
            "mass_msun": "Msun",
            "radius_rsun": "Rsun",
            "omega": "sqrt(G*Msun/Rsun^3), angular frequency",
            "r": "x=r_physical/R_star",
            "rho": "Msun/Rsun^3",
            "xi_r": "dimensionless",
            "xi_h": "dimensionless",
            "N": "dimensionless",
            "D": "dimensionless",
            "U": "|U_grav|/(G*M_star^2/R_star)",
            "gamma": "dimensionless diagnostic threshold from original PerTDE",
        },
        "constants_cgs": {"G": G_CGS, "Msun": M_SUN_CGS, "Rsun": R_SUN_CGS},
        "gamma_interpolation": "np.interp(M_star_cgs/1.9884e33, M-gamma[:,0], M-gamma[:,1]); endpoint clamping matches PerTDE",
        "gamma_table_sha256": sha256(gamma_path),
        "radial_interfaces": "Duplicate x entries preserve left/right interface values; no regridding or deduplication.",
        "mode_completeness": "Contains exactly the supplied summary modes; their orders can have gaps. k2_sum is the finite-mode spectral sum.",
        "models": records,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Saved {len(records)} models, {sum(x['n_modes'] for x in records)} modes to {args.output}"
    )


if __name__ == "__main__":
    main()

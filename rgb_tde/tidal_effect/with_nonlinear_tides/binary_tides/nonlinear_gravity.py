"""Cubic self-gravity of physical, real quadrupole eigenfunctions.

The input displacement for the zonal component is
``xi = radial(r) * Y_20 * e_r + horizontal(r) * grad_Omega(Y_20)``.
Both radial arrays are physical displacement per canonical mode coordinate.
No eigenfunction normalization is performed here. The returned radial tensor
``k[a,b,c] = sqrt(6) * K[(a,0),(b,0),(c,0)]`` multiplies the STF invariant
``tr(U_a U_b U_c) / 6`` in the cubic potential.

All lengths must use the same physical length unit, and density must use the
corresponding mass/length**3 unit. The package's units have G = 1.

The formula is a derivative-free radial reduction of the material-coordinate
gravitational energy. It includes a sharp vacuum boundary even when the last
density sample is nonzero. See ``audits/nonlinear/gravity.md`` for the boundary
terms, derivation, and finite-grid accuracy limits.
"""

from __future__ import annotations

from itertools import combinations_with_replacement, permutations

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid


def _prepare_profiles(radius, rho, radial, horizontal):
    """Validate profiles without differentiating through interfaces."""
    for value in (radius, rho, radial, horizontal):
        if np.iscomplexobj(value):
            raise ValueError("Gravity matching requires real eigenfunctions")
    r, density, u, v = [
        np.asarray(value, dtype=float) for value in (radius, rho, radial, horizontal)
    ]
    if r.ndim != 1 or len(r) < 2 or density.shape != r.shape:
        raise ValueError("radius and rho must be matching 1D profiles with at least two points")
    if u.ndim != 2 or u.shape != v.shape or u.shape[1] != len(r):
        raise ValueError("radial and horizontal must have shape (number of modes, number of radii)")
    if not all(np.all(np.isfinite(value)) for value in (r, density, u, v)):
        raise ValueError("Gravity matching profiles must be finite")
    if r[0] < 0 or r[-1] <= 0 or np.any(np.diff(r) < 0):
        raise ValueError("radius must be nonnegative and nondecreasing, with a positive outer radius")
    if np.any(density < 0):
        raise ValueError("Density must be nonnegative")
    if np.count_nonzero(np.diff(r) > 0) < 1:
        raise ValueError("At least two distinct radial coordinates are required")

    # A repeated radius encodes the inner and outer limits of an interface.
    # Normal displacement must agree so that the interface has one position.
    jumps = np.flatnonzero(np.diff(r) == 0)
    scale = max(float(np.max(np.abs(u), initial=0.0)), np.finfo(float).tiny)
    if jumps.size and not np.allclose(
        u[:, jumps], u[:, jumps + 1], rtol=5e-8, atol=5e-12 * scale
    ):
        raise ValueError("Radial displacement must be continuous across repeated-radius interfaces")

    if r[0] == 0:
        central = r == 0
        displacement_scale = max(scale, float(np.max(np.abs(v), initial=0.0)))
        tolerance = 5e-12 * max(displacement_scale, np.finfo(float).tiny)
        if np.any(np.abs(u[:, central]) > tolerance) or np.any(np.abs(v[:, central]) > tolerance):
            raise ValueError("Regular quadrupole displacements must vanish at the center")
        # Exact zeros make all removable central limits unambiguous.
        u, v = u.copy(), v.copy()
        u[:, central], v[:, central] = 0.0, 0.0
    else:
        # The unobserved central cell is explicitly closed with constant
        # density and displacement linear in r. This is an approximation to
        # be checked by resolving the center in the supplied grid.
        r = np.concatenate(([0.0], r))
        density = np.concatenate(([density[0]], density))
        u = np.pad(u, ((0, 0), (1, 0)))
        v = np.pad(v, ((0, 0), (1, 0)))
    return r, density, u, v


def gravity_couplings(radius, rho, radial, horizontal, *, gravitational_constant=1.0):
    """Return the symmetric canonical radial cubic self-gravity tensor.

    Parameters
    ----------
    radius, rho : array_like, shape (n_radius,)
        Physical radius and equilibrium density. Repeated radii represent
        one-sided interface limits. Vacuum starts immediately beyond the last
        sample, including when that sample's density is nonzero.
    radial, horizontal : array_like, shape (n_modes, n_radius)
        Canonical physical eigenfunctions, using the convention in the module
        docstring. The caller is responsible for the canonical normalization.
    gravitational_constant : float, optional
        G in the chosen units. The binary-tides code uses the default G = 1.

    Returns
    -------
    ndarray, shape (n_modes, n_modes, n_modes)
        ``sqrt(6) * K_000``, including only the self-gravitational part.

    Notes
    -----
    Cumulative and final integrals use the trapezoidal rule on the supplied
    grid. Refinement must resolve density and eigenfunction structure. Smooth
    resolved profiles have second-order integration errors. An unresolved
    jump must be represented by repeated radii, not smoothed across one cell.
    No Cowling approximation, pairwise volume quadrature, or numerical density
    derivative is used. Work is O(n_modes**3 * n_radius).
    """
    r, density, u, v = _prepare_profiles(radius, rho, radial, horizontal)
    if not np.isfinite(gravitational_constant) or gravitational_constant < 0:
        raise ValueError("gravitational_constant must be finite and nonnegative")
    count = u.shape[0]
    result = np.zeros((count, count, count))
    if count == 0 or gravitational_constant == 0:
        return result

    # M is the background enclosed mass. A and B are integrated displacement
    # sources for delta Phi_l=2 = -(4 pi G / 5) * (A/r**3 + r**2 B).
    mass = 4 * np.pi * cumulative_trapezoid(density * r**2, r, initial=0.0)
    inner = cumulative_trapezoid(
        density * r**3 * (2 * u + 6 * v), r, axis=-1, initial=0.0
    )
    outer_source = np.divide(
        density * (-3 * u + 6 * v), r**2,
        out=np.zeros_like(u), where=r > 0,
    )
    outer = -cumulative_trapezoid(
        outer_source[:, ::-1], r[::-1], axis=-1, initial=0.0
    )[:, ::-1]
    mass_over_r4 = np.divide(mass, r**4, out=np.zeros_like(r), where=r > 0)
    inner_over_r5 = np.divide(inner, r**5, out=np.zeros_like(u), where=r > 0)

    # int Y_20**3 dOmega = sqrt(5/pi)/7. The STF invariant has
    # tr(BASIS[0]**3) = 1/sqrt(6), hence the additional sqrt(6).
    angular = np.sqrt(30 / np.pi) / 7
    weight = density * r**2
    for a, b, c in combinations_with_replacement(range(count), 3):
        radial_product = u[a] * u[b] * u[c]
        mixed_product = u[a] * v[b] * v[c] + v[a] * u[b] * v[c] + v[a] * v[b] * u[c]
        kernel = mass_over_r4 * (6 * radial_product - 9 * mixed_product)
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            radial_pair = u[i] * u[j]
            mixed_pair = u[i] * v[j] + v[i] * u[j]
            kernel -= (4 * np.pi / 5) * (
                12 * inner_over_r5[k] * (radial_pair - mixed_pair)
                + outer[k] * (2 * radial_pair + 3 * mixed_pair + 15 * v[i] * v[j])
            )
        value = gravitational_constant * angular * trapezoid(weight * kernel, r)
        for indices in set(permutations((a, b, c))):
            result[indices] = value
    return result

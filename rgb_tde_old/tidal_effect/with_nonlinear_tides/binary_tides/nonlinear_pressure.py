"""Match the intrinsic cubic pressure potential of quadrupolar fluid modes.

The radial functions supplied here multiply unit-normalized real spherical
harmonics: ``xi = radial * Y_2m * n + horizontal * grad_Omega(Y_2m)``.
They must already be the physical displacement per canonical mode coordinate.
This module does not infer their normalization, an equation of state, or a
gravitational contribution from the linear tidal overlap.
"""

from functools import lru_cache
from itertools import permutations

import numpy as np


def _real_array(value, name):
    if value is None or np.iscomplexobj(value):
        raise ValueError(f"{name} must be explicitly supplied as real finite data")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be real finite data") from error
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _eos_profile(value, radius, name):
    array = _real_array(value, name)
    if array.ndim == 0:
        return np.full(radius.shape, float(array))
    if array.shape != radius.shape:
        raise ValueError(f"{name} must be a scalar or have the same shape as radius")
    return array


@lru_cache(maxsize=1)
def _angular_integrals():
    """Exact polynomial quadrature, up to floating-point roundoff, for l=2.

    The Cartesian gradient is a linear combination of four angular matrices.
    Its cubic contractions contain polynomials of degree at most twelve in n.
    Eight Gauss-Legendre nodes and sixteen azimuths integrate these exactly.
    """
    mu, mu_weight = np.polynomial.legendre.leggauss(8)
    phi = 2 * np.pi * np.arange(16) / 16
    mu, phi = np.meshgrid(mu, phi, indexing="ij")
    transverse = np.sqrt(1 - mu**2)
    n = np.stack((transverse * np.cos(phi), transverse * np.sin(phi), mu), axis=-1)
    n = n.reshape(-1, 3)
    weight = np.repeat(mu_weight, 16) * (2 * np.pi / 16)

    tensor = np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
    c = np.sqrt(15 / (8 * np.pi))
    nn = np.einsum("ai,aj->aij", n, n)
    projection = np.eye(3) - nn
    s = np.einsum("ai,ij,aj->a", n, tensor, n)
    harmonic = c * s
    angular_gradient = 2 * c * (n @ tensor - s[:, None] * n)
    angular_hessian = 2 * c * (
        np.einsum("aij,jk,akl->ail", projection, tensor, projection)
        - s[:, None, None] * projection
    )
    ng = np.einsum("ai,aj->aij", n, angular_gradient)
    matrices = np.stack(
        (
            harmonic[:, None, None] * nn,
            ng.transpose(0, 2, 1),
            ng + harmonic[:, None, None] * projection,
            angular_hessian - ng,
        ),
        axis=1,
    )
    divergence = np.trace(matrices, axis1=-2, axis2=-1)
    pair_trace = np.einsum("axij,ayji->axy", matrices, matrices)
    triple_trace = np.einsum("axij,ayjk,azki->axyz", matrices, matrices, matrices)
    ddd = np.einsum("a,ax,ay,az->xyz", weight, divergence, divergence, divergence)
    d_pair = np.einsum("a,ax,ayz->xyz", weight, divergence, pair_trace)
    d_pair = d_pair + d_pair.transpose(1, 2, 0) + d_pair.transpose(2, 0, 1)
    triple = np.einsum("a,axyz->xyz", weight, triple_trace + triple_trace.swapaxes(2, 3))
    return ddd, d_pair, triple


def pressure_couplings(radius, pressure, gamma1, dgamma1_dlnrho, radial, horizontal):
    """Return the symmetric canonical cubic pressure coefficients ``k[n,m,p]``.

    Parameters
    ----------
    radius, pressure : arrays, shape (number of radial points,)
        Physical radial coordinates and equilibrium pressure in consistent
        units. The grid must have at least three strictly increasing points.
        Integration covers exactly the supplied radial interval.
    gamma1, dgamma1_dlnrho : scalar or arrays with the shape of radius
        Adiabatic EOS index and its density derivative at fixed material
        entropy and composition. Both arguments are required. Passing an
        explicit zero derivative selects a local constant-Gamma closure. A
        spatial derivative along a stratified background is not equivalent.
    radial, horizontal : arrays, shape (number of modes, number of radial points)
        Physical displacement per canonical coordinate, with normalized
        ``Y_2m`` and ``r * grad(Y_2m) = grad_Omega(Y_2m)`` angular conventions.
        Their eigenfunction sign and canonical scaling are retained.

    Returns
    -------
    k : array, shape (number of modes,) * 3
        ``k[n,m,p] = sqrt(6) * K[(n,0),(m,0),(p,0)]``. Consequently the pressure
        contribution is ``V3 = sum(k[n,m,p] * tr(U_n U_m U_p)) / 6`` for unit
        STF matrices with ``T_20 = diag(-1,-1,2)/sqrt(6)``. Add a separately
        matched self-gravity coefficient before evolving the full fluid model.

    Notes
    -----
    Three-point second-order derivatives use the nonuniform radial grid.
    Positive trapezoidal radial weights avoid overshooting quadrature weights
    on highly nonuniform stellar meshes. Resolve radial convergence in the
    stellar-model preparation step. Repeated interface radii are rejected:
    merge them only when both one-sided data agree, or integrate independently
    resolved smooth segments and sum their coefficients.
    """
    r = _real_array(radius, "radius")
    p = _real_array(pressure, "pressure")
    if r.ndim != 1 or len(r) < 3 or np.any(r < 0) or r[-1] <= 0:
        raise ValueError("radius must be a nonnegative 1D grid with at least three points")
    spacing = np.diff(r)
    if np.any(spacing <= 0):
        raise ValueError(
            "radius must be strictly increasing: repeated interfaces require separate "
            "smooth segments, or an explicit merge after verifying equal one-sided data"
        )
    if p.shape != r.shape or np.any(p < 0):
        raise ValueError("pressure must match radius and be nonnegative")
    gamma = _eos_profile(gamma1, r, "gamma1")
    gamma_derivative = _eos_profile(dgamma1_dlnrho, r, "dgamma1_dlnrho")
    if np.any(gamma <= 0):
        raise ValueError("gamma1 must be positive")
    u = _real_array(radial, "radial")
    v = _real_array(horizontal, "horizontal")
    if u.ndim != 2 or u.shape[1] != len(r) or v.shape != u.shape:
        raise ValueError("radial and horizontal must have matching (mode, radius) shapes")
    count = len(u)
    if count == 0:
        return np.zeros((0, 0, 0))
    if r[0] == 0:
        amplitude = np.maximum(np.max(np.abs(u), axis=1), np.max(np.abs(v), axis=1))
        tolerance = 128 * np.finfo(float).eps * amplitude
        if np.any(np.abs(u[:, 0]) > tolerance) or np.any(np.abs(v[:, 0]) > tolerance):
            raise ValueError("regular l=2 eigenfunctions must vanish at radius=0")

    # Scale the independent coordinate before differentiation to avoid carrying
    # very large physical length units in the finite-difference weights.
    normalized_radius = r / r[-1]
    du = np.gradient(u, normalized_radius, axis=1, edge_order=2) / r[-1]
    dv = np.gradient(v, normalized_radius, axis=1, edge_order=2) / r[-1]
    u_over_r = np.divide(u, r[None, :], out=du.copy(), where=r[None, :] != 0)
    v_over_r = np.divide(v, r[None, :], out=dv.copy(), where=r[None, :] != 0)
    coefficients = np.stack((du, dv, u_over_r, v_over_r), axis=-1)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("radial derivatives are unresolved or outside floating-point range")

    ddd, d_pair, triple = _angular_integrals()
    kernel = (
        (((gamma - 1) ** 2 + gamma_derivative)[:, None, None, None] * ddd)
        + (gamma - 1)[:, None, None, None] * d_pair
        + triple
    )
    weights = np.empty_like(r)
    weights[0] = spacing[0] / 2
    weights[-1] = spacing[-1] / 2
    weights[1:-1] = (spacing[:-1] + spacing[1:]) / 2
    weights *= -np.sqrt(6.0) * p * r**2

    result = np.empty((count, count, count))
    for first in range(count):
        for second in range(first, count):
            contracted = np.einsum(
                "ra,rb,rabc->rc", coefficients[first], coefficients[second], kernel,
                optimize=True,
            )
            values = np.einsum(
                "rc,prc,r->p", contracted, coefficients[second:], weights, optimize=True
            )
            for third, value in enumerate(values, start=second):
                for indices in set(permutations((first, second, third))):
                    result[indices] = value
    if not np.all(np.isfinite(result)):
        raise ValueError("pressure coefficients are outside floating-point range")
    return result

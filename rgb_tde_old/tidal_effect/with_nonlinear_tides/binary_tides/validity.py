"""Sample the material deformation gradient of retained quadrupole modes.

These estimates check supplied mode states, not the continuous trajectory.
They are neither upper/lower bounds over the star nor integration events.
Refine the radial and angular sampling before interpreting an extremum.
The derivative estimate also depends on the resolution of the input stellar
eigenfunctions, independently of the sampling parameters here.
"""

from functools import lru_cache

import numpy as np

from .star import Star
from .tensors import BASIS


def _positive_integer(value, name, minimum):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer at least {minimum}")


@lru_cache(maxsize=8)
def _angular_gradient_matrices(order):
    """Four exact angular factors of d_j xi_i, at a finite set of directions."""
    polar, _ = np.polynomial.legendre.leggauss(order)
    azimuth = np.arange(2 * order) * np.pi / order
    polar, azimuth = np.meshgrid(polar, azimuth, indexing="ij")
    transverse = np.sqrt(1 - polar**2)
    directions = np.stack(
        (transverse * np.cos(azimuth), transverse * np.sin(azimuth), polar), axis=-1
    ).reshape(-1, 3)
    # Explicit axes complement the polar grid, which does not include poles.
    directions = np.concatenate((directions, np.eye(3), -np.eye(3)), axis=0)
    nn = np.einsum("di,dj->dij", directions, directions)
    projection = np.eye(3) - nn
    tensor_n = np.einsum("aij,dj->dai", BASIS, directions)
    scalar = np.einsum("di,dai->da", directions, tensor_n)
    coefficient = np.sqrt(15 / (8 * np.pi))
    harmonic = coefficient * scalar
    angular_gradient = 2 * coefficient * (
        tensor_n - scalar[:, :, None] * directions[:, None, :]
    )
    angular_hessian = 2 * coefficient * (
        np.einsum("dij,ajk,dkl->dail", projection, BASIS, projection)
        - scalar[:, :, None, None] * projection[:, None, :, :]
    )
    n_gradient = directions[:, None, :, None] * angular_gradient[:, :, None, :]
    matrices = np.stack((
        harmonic[:, :, None, None] * nn[:, None, :, :],
        np.swapaxes(n_gradient, -1, -2),
        n_gradient + harmonic[:, :, None, None] * projection[:, None, :, :],
        angular_hessian - n_gradient,
    ))
    matrices.setflags(write=False)
    return matrices


def _radial_coefficients(star, radial_samples):
    """Estimate radial derivatives separately on each side of interfaces."""
    radius = star.radius * star.r
    if len(radius) < 2 or radius[0] < 0 or radius[-1] <= 0:
        raise ValueError("Deformation metrics need at least two physical radial points")
    phase = np.where(star.D < 0, -1.0, 1.0)
    normalization = phase / np.sqrt(star.mass * star.N)
    radial = star.xi_r * normalization[:, None]
    horizontal = star.xi_h * normalization[:, None]
    if radius[0] == 0:
        amplitude = np.maximum(np.max(abs(radial), axis=1), np.max(abs(horizontal), axis=1))
        tolerance = 128 * np.finfo(float).eps * amplitude
        if np.any(abs(radial[:, 0]) > tolerance) or np.any(abs(horizontal[:, 0]) > tolerance):
            raise ValueError("Regular l=2 eigenfunctions must vanish at radius=0")

    boundaries = np.r_[0, np.flatnonzero(np.diff(radius) == 0) + 1, len(radius)]
    derivative_r = np.empty_like(radial)
    derivative_h = np.empty_like(horizontal)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start < 2:
            raise ValueError("Each side of a repeated radial interface needs at least two points")
        coordinate = radius[start:stop] / radius[-1]
        order = 2 if stop - start >= 3 else 1
        derivative_r[:, start:stop] = np.gradient(
            radial[:, start:stop], coordinate, axis=-1, edge_order=order
        ) / radius[-1]
        derivative_h[:, start:stop] = np.gradient(
            horizontal[:, start:stop], coordinate, axis=-1, edge_order=order
        ) / radius[-1]

    radial_ratio = np.divide(
        radial, radius, out=derivative_r.copy(), where=radius != 0
    )
    horizontal_ratio = np.divide(
        horizontal, radius, out=derivative_h.copy(), where=radius != 0
    )
    coefficients = np.stack(
        (derivative_r, derivative_h, radial_ratio, horizontal_ratio), axis=-1
    )
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Material gradients are unresolved or outside floating-point range")
    if radial_samples is None or radial_samples >= len(radius):
        selected = np.arange(len(radius))
    else:
        selected = np.unique(np.r_[
            np.linspace(0, len(radius) - 1, radial_samples).round().astype(int),
            boundaries[:-1], boundaries[1:] - 1,
        ])
    return coefficients[:, selected], len(selected)


def deformation_metrics(star: Star, u, radial_samples=96, angular_order=6):
    """Return sampled gradient and material-Jacobian estimates for each state.

    Parameters
    ----------
    star : Star
        The same fixed stellar model and mode order as the canonical states.
    u : array, shape (..., n_modes, 5)
        Real canonical coordinates, including arbitrary batch/time axes.
    radial_samples : integer >= 2, or None
        Approximate number of retained radial grid points. Both endpoints of
        every smooth segment are always added. None uses the full radial grid.
        Derivatives are estimated on the original grid before subsampling.
    angular_order : integer >= 2
        Use this many Gauss-Legendre polar directions and twice this many
        azimuths, supplemented by the six Cartesian axes.

    Returns
    -------
    dict
        ``max_strain_sampled`` is max ||d_j xi_i||_2, the largest singular
        value of the full material displacement gradient, not its symmetric
        part. ``min_jacobian_sampled`` is min det(I+d_j xi_i). Both arrays
        have the batch shape of u, and are zero-dimensional for a single
        state. The two ``*_sample_count`` entries describe spatial sampling.

    Notes
    -----
    With xi=f(r) Y n+h(r) grad_Omega(Y), and P=I-nn, the exact angular
    gradient is f'Y nn + h' g n + (f-h)n g/r + f Y P/r + h H/r, where
    g=grad_Omega(Y) and H is its covariant angular Hessian. At the center,
    regular f/r and h/r use their estimated radial-derivative limits.

    Small sampled strain and positive sampled Jacobian are useful checks,
    but do not establish a global bound or justify a disruption prediction.
    """
    star.validate()
    if radial_samples is not None:
        _positive_integer(radial_samples, "radial_samples", 2)
    _positive_integer(angular_order, "angular_order", 2)
    if np.iscomplexobj(u):
        raise ValueError("Canonical mode coordinates must be real")
    states = np.asarray(u, dtype=float)
    count = len(star.omega)
    if states.shape[-2:] != (count, 5) or not np.all(np.isfinite(states)):
        raise ValueError("Canonical coordinates must be finite with shape (..., n_modes, 5)")
    angular = _angular_gradient_matrices(int(angular_order))
    direction_count = angular.shape[1]
    batch_shape = states.shape[:-2]
    if count == 0:
        return {
            "max_strain_sampled": np.zeros(batch_shape),
            "min_jacobian_sampled": np.ones(batch_shape),
            "radial_sample_count": 0,
            "angular_sample_count": direction_count,
        }
    radial, radius_count = _radial_coefficients(star, radial_samples)
    states = states.reshape(-1, count, 5)
    strain = np.empty(len(states))
    jacobian = np.empty(len(states))
    # Bound temporary tensor memory independently of the number of states.
    chunk_size = max(1, min(32, 131072 // (radius_count * direction_count)))
    for start in range(0, len(states), chunk_size):
        stop = min(start + chunk_size, len(states))
        coefficients = np.einsum("tna,nrk->trka", states[start:stop], radial, optimize=True)
        gradient = np.einsum("trka,kdaij->trdij", coefficients, angular, optimize=True)
        singular_values = np.linalg.svd(gradient, compute_uv=False)
        strain[start:stop] = singular_values[..., 0].max(axis=(1, 2))
        jacobian[start:stop] = np.linalg.det(gradient + np.eye(3)).min(axis=(1, 2))
    return {
        "max_strain_sampled": strain.reshape(batch_shape),
        "min_jacobian_sampled": jacobian.reshape(batch_shape),
        "radial_sample_count": radius_count,
        "angular_sample_count": direction_count,
    }

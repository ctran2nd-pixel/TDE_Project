r"""Tests for the STF basis and the tidal field.

Each test checks an identity that holds for a reason statable in one sentence:
orthonormality makes contractions dot products; the trace drops out of a
projection; the projected tidal tensor is the field; the analytic rate is the
derivative. The tidal field enters both the mode forcing and the orbital
backreaction, so an error here would break energy conservation only at second
order -- easy to miss in a full run, impossible to miss here.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.stf import (  # noqa: E402
    BASIS,
    basis_error,
    field_components,
    field_rate_components,
    tidal_tensor,
    to_components,
    to_tensor,
)


def random_rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def random_positions(rng, n=40) -> np.ndarray:
    """Directions uniform on the sphere, distances spanning two decades."""
    R = rng.normal(size=(3, n))
    return R / np.linalg.norm(R, axis=0) * 10 ** rng.uniform(-0.5, 1.5, n)


# ----------------------------------------------------------------------
# the basis
# ----------------------------------------------------------------------
def test_basis_is_the_one_in_theory():
    """The five matrices exactly as THEORY.md writes them (and the old tensors.py)."""
    s2, s6 = np.sqrt(2.0), np.sqrt(6.0)
    expected = np.zeros((5, 3, 3))
    expected[0] = np.diag([-1, -1, 2]) / s6
    expected[1] = np.diag([1, -1, 0]) / s2
    expected[2][0, 1] = expected[2][1, 0] = 1 / s2
    expected[3][0, 2] = expected[3][2, 0] = 1 / s2
    expected[4][1, 2] = expected[4][2, 1] = 1 / s2
    assert np.array_equal(BASIS, expected)


def test_basis_orthonormal_symmetric_tracefree():
    r""":math:`B_a:B_b=\delta_{ab}`, so five-vector dot products are tensor contractions."""
    assert basis_error() < 1e-15
    assert np.allclose(np.einsum("aij,bij->ab", BASIS, BASIS), np.eye(5), atol=1e-15)


def test_basis_is_read_only():
    """A module constant that can be overwritten in place is a global bug waiting."""
    with pytest.raises(ValueError):
        BASIS[0, 0, 0] = 1.0


def test_contraction_is_a_dot_product():
    """S:T equals the Euclidean product of the components."""
    rng = np.random.default_rng(1)
    s, t = rng.normal(size=5), rng.normal(size=5)
    assert np.isclose(np.sum(to_tensor(s) * to_tensor(t)), s @ t, rtol=1e-14)


# ----------------------------------------------------------------------
# components <-> tensors
# ----------------------------------------------------------------------
def test_round_trip_components():
    """components -> tensor -> components is the identity."""
    c = np.random.default_rng(2).normal(size=(5, 17))
    assert np.allclose(to_components(to_tensor(c)), c, atol=1e-14)


def test_projection_keeps_only_the_stf_part():
    r"""For a general tensor, projection discards the trace and antisymmetric part.

    The trace part is :math:`\delta_{ij}` in :math:`\mathcal E`; that it drops
    out of the projection is why the field components need no
    :math:`\delta_{ij}` term.
    """
    T = np.random.default_rng(3).normal(size=(3, 3, 6))
    sym = 0.5 * (T + T.transpose(1, 0, 2))
    stf = sym - np.einsum("iik->k", T)[None, None, :] / 3 * np.eye(3)[:, :, None]
    assert np.allclose(to_tensor(to_components(T)), stf, atol=1e-14)
    assert np.allclose(to_components(np.eye(3)), 0.0, atol=1e-16)


def test_axis_argument_places_the_tensor_where_the_components_were():
    """(n, 5, N) at axis=1 becomes (n, 3, 3, N), slice by slice; negative axes too."""
    c = np.random.default_rng(4).normal(size=(4, 5, 7))
    T = to_tensor(c, axis=1)
    assert T.shape == (4, 3, 3, 7)
    for n in range(4):
        for k in range(7):
            assert np.allclose(T[n, :, :, k], to_tensor(c[n, :, k]), atol=1e-15)
    assert np.allclose(to_components(T, axis=1), c, atol=1e-14)
    assert np.allclose(to_tensor(np.moveaxis(c, 1, -1), axis=-1),
                       np.moveaxis(T, (1, 2), (-2, -1)), atol=1e-15)


def test_shape_errors_are_refused():
    """A wrong axis or length raises rather than broadcasting into nonsense."""
    with pytest.raises(ValueError):
        to_tensor(np.zeros((4, 3)))
    with pytest.raises(ValueError):
        to_components(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        field_components(np.zeros(4))
    with pytest.raises(ValueError):
        field_components(np.zeros(3))
    with pytest.raises(ValueError):
        field_rate_components(np.ones(3), np.ones((3, 2)))


# ----------------------------------------------------------------------
# the tidal field
# ----------------------------------------------------------------------
def test_field_is_the_projection_of_the_tidal_tensor():
    r""":math:`f_a=B_a:(\delta-3\boldsymbol n\boldsymbol n)/r^3` at random positions."""
    R = random_positions(np.random.default_rng(5))
    f = field_components(R)
    scale = np.max(np.abs(f), axis=0)
    assert np.max(np.abs(to_components(tidal_tensor(R)) - f) / scale) < 1e-14
    assert np.max(np.abs(to_tensor(f) - tidal_tensor(R)) / scale) < 1e-14


def test_tidal_tensor_traceless_with_newtonian_eigenvalues():
    r"""Vacuum tidal tensor: traceless, :math:`r^3\lambda=(-2,1,1)` (pertde's check)."""
    R = random_positions(np.random.default_rng(6))
    E = tidal_tensor(R)
    r = np.linalg.norm(R, axis=0)
    assert np.max(np.abs(np.einsum("iik->k", E)) * r**3) < 1e-13
    eig = np.sort(np.linalg.eigvalsh(np.moveaxis(E, -1, 0)), axis=1) * r[:, None] ** 3
    assert np.allclose(eig, [-2.0, 1.0, 1.0], atol=1e-12)


def test_field_on_a_circular_orbit_matches_theory():
    r"""For :math:`\boldsymbol n=(\cos\phi,\sin\phi,0)` THEORY.md gives

    :math:`f_0=\sqrt{3/2}/r^3`, :math:`f_1=-3\cos2\phi/(\sqrt2r^3)`,
    :math:`f_2=-3\sin2\phi/(\sqrt2r^3)`, :math:`f_3=f_4=0` -- the components
    the circular initial state is built from.
    """
    phi = np.linspace(0, 2 * np.pi, 13)
    r = 7.0
    f = field_components(r * np.array([np.cos(phi), np.sin(phi), 0 * phi]))
    assert np.allclose(f[0], np.sqrt(1.5) / r**3, rtol=1e-14)
    assert np.allclose(f[1], -3 * np.cos(2 * phi) / (np.sqrt(2) * r**3), atol=1e-17)
    assert np.allclose(f[2], -3 * np.sin(2 * phi) / (np.sqrt(2) * r**3), atol=1e-17)
    assert np.allclose(f[3:], 0.0, atol=1e-18)


def test_sign_convention_stretches_along_the_line_of_centres():
    r""":math:`\mathcal E_{nn}=-2M/r^3<0`: the companion stretches the star toward it.

    THEORY.md fixes this sign; flipping it would make tides compress the star
    along the axis, and the static response :math:`Q=-\lambda\mathcal E` would
    have the wrong sign.
    """
    n = np.array([0.6, 0.0, 0.8])
    E = to_tensor(field_components(3.0 * n))
    assert np.isclose(n @ E @ n, -2.0 / 27.0, rtol=1e-14)


def test_field_rotates_as_a_tensor():
    r""":math:`f(O\boldsymbol R)` is :math:`O\,f(\boldsymbol R)\,O^{\sf T}`, for field and rate."""
    rng = np.random.default_rng(7)
    rot = random_rotation(rng)
    R, V = random_positions(rng, 10), rng.normal(size=(3, 10))
    rotate = lambda c: np.einsum("ij,jkn,lk->iln", rot, to_tensor(c), rot)  # noqa: E731
    assert np.allclose(to_tensor(field_components(rot @ R)), rotate(field_components(R)),
                       rtol=1e-12, atol=1e-14)
    assert np.allclose(to_tensor(field_rate_components(rot @ R, rot @ V)),
                       rotate(field_rate_components(R, V)), rtol=1e-12, atol=1e-14)


def test_field_scaling():
    r"""Homogeneity: :math:`f(sR)=f/s^3` and :math:`\dot f(sR,V)=\dot f/s^4`."""
    rng = np.random.default_rng(8)
    R, V = random_positions(rng, 5), rng.normal(size=(3, 5))
    assert np.allclose(field_components(2.5 * R), field_components(R) / 2.5**3, rtol=1e-13)
    assert np.allclose(field_rate_components(2.5 * R, V),
                       field_rate_components(R, V) / 2.5**4, rtol=1e-13)


def test_field_rate_matches_finite_differences():
    r"""Analytic :math:`\dot f` against a sixth-order central difference.

    Along :math:`\boldsymbol R(t)=\boldsymbol R_0+\boldsymbol Vt` the exact rate
    is :math:`\dot f(\boldsymbol R_0,\boldsymbol V)`. With step
    :math:`h=10^{-3}r/|V|` the truncation error is :math:`\sim h^6\sim10^{-18}`
    and roundoff :math:`\sim\epsilon/h\sim10^{-13}` relative, so :math:`10^{-10}`
    is generous yet would catch any wrong power or coefficient. Radial, purely
    tangential and generic velocities are all tested, because the -6 and the 15
    are exercised by different ones.
    """
    rng = np.random.default_rng(9)
    R0 = random_positions(rng, 12)
    V = rng.normal(size=(3, 12))
    V[:, 0] = R0[:, 0]                                   # purely radial
    V[:, 1] = np.cross(R0[:, 1], [0.0, 0.0, 1.0])       # purely tangential
    h = 1e-3 * np.linalg.norm(R0, axis=0) / np.linalg.norm(V, axis=0)
    weights = {1: 45 / 60, 2: -9 / 60, 3: 1 / 60}
    fd = sum(w * (field_components(R0 + k * h * V) - field_components(R0 - k * h * V))
             for k, w in weights.items()) / h
    exact = field_rate_components(R0, V)
    scale = np.max(np.abs(exact), axis=0)
    assert np.max(np.abs(fd - exact) / scale) < 1e-10


def test_single_time_and_batched_agree():
    """Every function accepts one time (no trailing axis) and gives the same column."""
    rng = np.random.default_rng(10)
    R, V = random_positions(rng, 4), rng.normal(size=(3, 4))
    for k in range(4):
        assert np.allclose(field_components(R[:, k]), field_components(R)[:, k], rtol=1e-15)
        assert np.allclose(field_rate_components(R[:, k], V[:, k]),
                           field_rate_components(R, V)[:, k], rtol=1e-15)
        assert np.allclose(tidal_tensor(R[:, k]), tidal_tensor(R)[:, :, k], rtol=1e-15)

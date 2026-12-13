r"""Symmetric trace-free (STF) tensors in five real components, and the tidal field.

A quadrupole, a tidal tensor and every mode amplitude in this package is a real
symmetric trace-free :math:`3\times3` tensor, which has five independent
components. They are stored as coefficients on the orthonormal basis

.. math::
   B_0 = \tfrac{1}{\sqrt6}\,{\rm diag}(-1,-1,2), \qquad
   B_1 = \tfrac{1}{\sqrt2}\,{\rm diag}(1,-1,0),

.. math::
   B_2 = \tfrac{1}{\sqrt2}(e_xe_y^{\sf T}+e_ye_x^{\sf T}),\quad
   B_3 = \tfrac{1}{\sqrt2}(e_xe_z^{\sf T}+e_ze_x^{\sf T}),\quad
   B_4 = \tfrac{1}{\sqrt2}(e_ye_z^{\sf T}+e_ze_y^{\sf T}),

with :math:`B_a:B_b=\delta_{ab}`. Orthonormality is the whole point: a full
contraction :math:`S:T=S_{ij}T_{ij}` becomes the Euclidean dot product of the
five-vectors, and :math:`T=\sum_a T_aB_a` is inverted by :math:`T_a=B_a:T`.

The tidal field
---------------
A point mass :math:`M` at relative position :math:`\boldsymbol R` (distance
:math:`r`, direction :math:`\boldsymbol n`) produces on the other body the tidal
tensor :math:`\mathcal E_{ij}=M(\delta_{ij}-3n_in_j)/r^3` (THEORY.md; same sign
as pertde). Since every :math:`B_a` is traceless the :math:`\delta_{ij}` drops
out of the projection, and the unit-mass components are

.. math:: f_a(\boldsymbol R) = B_a:\frac{\delta-3\boldsymbol n\boldsymbol n}{r^3}
          = -\frac{3\,\boldsymbol n\!\cdot\!B_a\!\cdot\!\boldsymbol n}{r^3}.

Their time derivative along :math:`\dot{\boldsymbol R}=\boldsymbol V` follows
from :math:`f_a=-3\,\boldsymbol R\!\cdot\!B_a\!\cdot\!\boldsymbol R/r^5`:

.. math:: \dot f_a = \frac{-6\,\boldsymbol V\!\cdot\!B_a\!\cdot\!\boldsymbol n
          + 15\,(\boldsymbol n\!\cdot\!B_a\!\cdot\!\boldsymbol n)
          (\boldsymbol n\!\cdot\!\boldsymbol V)}{r^4}.

It is evaluated analytically, as pertde does for ``dEdt``: the field varies by
orders of magnitude across a close passage and a finite difference on the
output grid loses accuracy exactly at pericentre. The tests compare it against
a high-order finite difference, and the 1/r^4 power and the 15 are the parts
that a sign or chain-rule slip would break.

Array convention
----------------
Time is on the **last** axis, as in pertde: a position is ``(3,)`` or
``(3, N)``, field components ``(5,)`` or ``(5, N)``, a tensor ``(3, 3)`` or
``(3, 3, N)``. The five-component axis sits wherever the caller says
(``axis``) in :func:`to_tensor` / :func:`to_components`, so ``(n, 5, N)`` mode
arrays convert in place to ``(n, 3, 3, N)``.
"""

from __future__ import annotations

import numpy as np

#: The orthonormal STF basis, shape ``(5, 3, 3)``; ``B_a:B_b = delta_ab``.
BASIS = np.zeros((5, 3, 3))
BASIS[0] = np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
BASIS[1] = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)
for _a, (_i, _j) in enumerate([(0, 1), (0, 2), (1, 2)], start=2):
    BASIS[_a, _i, _j] = BASIS[_a, _j, _i] = 1.0 / np.sqrt(2.0)
del _a, _i, _j
BASIS.flags.writeable = False

#: ``BASIS`` flattened to ``(5, 9)``, so a projection is one matrix product.
_BASIS_FLAT = BASIS.reshape(5, 9)


def basis_error() -> float:
    r"""Largest deviation of the basis from orthonormal, symmetric, trace-free.

    Returns :math:`\max(|B_a:B_b-\delta_{ab}|,\ |B_a-B_a^{\sf T}|,\
    |{\rm tr}\,B_a|)`; zero to rounding. A free check on the table above.
    """
    gram = np.einsum("aij,bij->ab", BASIS, BASIS)
    return float(max(np.max(np.abs(gram - np.eye(5))),
                     np.max(np.abs(BASIS - BASIS.transpose(0, 2, 1))),
                     np.max(np.abs(np.trace(BASIS, axis1=1, axis2=2)))))


def _check_axis(shape: tuple, axis: int, size: int, what: str) -> int:
    ndim = len(shape)
    if not -ndim <= axis < ndim:
        raise ValueError(f"{what}: axis {axis} out of range for shape {shape}")
    axis %= ndim
    if shape[axis] != size:
        raise ValueError(
            f"{what}: expected length {size} on axis {axis}, got shape {shape}")
    return axis


def to_tensor(c, axis: int = 0) -> np.ndarray:
    r"""Rebuild tensors :math:`T_{ij}=\sum_a c_aB_{a,ij}` from components.

    Parameters
    ----------
    c : array_like
        Components, with the length-5 axis at ``axis``.
    axis : int
        Position of the component axis. The ``(3, 3)`` pair replaces it.

    Returns
    -------
    ndarray
        ``c.shape`` with the 5 at ``axis`` replaced by ``3, 3``: ``(5,)`` gives
        ``(3, 3)``, ``(5, N)`` gives ``(3, 3, N)``, and ``(n, 5, N)`` with
        ``axis=1`` gives ``(n, 3, 3, N)``.
    """
    c = np.asarray(c, dtype=float)
    axis = _check_axis(c.shape, axis, 5, "to_tensor")
    moved = np.moveaxis(c, axis, -1)
    tensors = (moved @ _BASIS_FLAT).reshape(moved.shape[:-1] + (3, 3))
    return np.moveaxis(tensors, (-2, -1), (axis, axis + 1))


def to_components(T, axis: int = 0) -> np.ndarray:
    r"""Project tensors onto the basis, :math:`c_a=B_a:T`.

    Projection discards the trace and the antisymmetric part, so for a general
    :math:`3\times3` input this returns its STF part; ``to_tensor`` of the
    result is :math:`\tfrac12(T+T^{\sf T})-\tfrac13({\rm tr}\,T)\,\delta`.

    Parameters
    ----------
    T : array_like
        Tensors, with the ``(3, 3)`` pair at axes ``axis, axis + 1``.
    axis : int
        Position of the first tensor index. The length-5 axis replaces the pair.

    Returns
    -------
    ndarray
        ``(3, 3)`` gives ``(5,)``, ``(3, 3, N)`` gives ``(5, N)``.
    """
    T = np.asarray(T, dtype=float)
    ndim = T.ndim
    if ndim < 2 or not -ndim + 1 <= axis < ndim - 1:
        raise ValueError(f"to_components: axis {axis} invalid for shape {T.shape}")
    axis %= ndim
    if T.shape[axis] != 3 or T.shape[axis + 1] != 3:
        raise ValueError(
            f"to_components: expected (3, 3) at axes {axis}, {axis + 1}, "
            f"got shape {T.shape}")
    moved = np.moveaxis(T, (axis, axis + 1), (-2, -1))
    flat = moved.reshape(moved.shape[:-2] + (9,))
    return np.moveaxis(flat @ _BASIS_FLAT.T, -1, axis)


def _position(R, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(r, n)`` for a ``(3,)`` or ``(3, N)`` position, validated.

    Both branches form :math:`x^2+y^2+z^2` in the same order, so one state and a
    stack of states give bit-identical results.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim == 1 and R.shape[0] == 3:
        x, y, z = R.tolist()
        r = np.sqrt(x * x + y * y + z * z)
        if not r > 0:
            raise ValueError(f"{what}: separation must be positive, got R = {R}")
        return r, R / r
    if R.ndim != 2 or R.shape[0] != 3:
        raise ValueError(f"{what}: R must have shape (3,) or (3, N), got {R.shape}")
    r = np.sqrt(np.sum(R * R, axis=0))
    if not np.all(r > 0):
        raise ValueError(f"{what}: separation must be positive at every sample")
    return r, R / r


def _outer_components(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r""":math:`B_a:(\boldsymbol a\boldsymbol b^{\sf T})` for ``(3[,N])`` vectors."""
    if a.ndim == 1:
        return _BASIS_FLAT @ np.outer(a, b).ravel()
    outer = a[:, None] * b[None, :]
    return _BASIS_FLAT @ outer.reshape((9,) + outer.shape[2:])


def field_components(R) -> np.ndarray:
    r"""Unit-mass tidal field :math:`f_a=-3\,\boldsymbol n\!\cdot\!B_a\!\cdot\!\boldsymbol n/r^3`.

    The tidal tensor on body A is :math:`M_B f_a B_a`.

    Parameters
    ----------
    R : array_like, shape (3,) or (3, N)
        Relative position, code units.

    Returns
    -------
    ndarray, shape (5,) or (5, N)
        Field per unit companion mass, :math:`R_\odot^{-3}`; times
        :math:`M_B` (with :math:`G=1`) it is in :math:`1/t_0^2`.
    """
    r, n = _position(R, "field_components")
    return -3.0 * _outer_components(n, n) / r**3


def field_rate_components(R, V) -> np.ndarray:
    r"""Analytic :math:`\dot f_a` along :math:`\dot{\boldsymbol R}=\boldsymbol V`.

    .. math:: \dot f_a = \bigl[-6\,\boldsymbol V\!\cdot\!B_a\!\cdot\!\boldsymbol n
              + 15\,(\boldsymbol n\!\cdot\!B_a\!\cdot\!\boldsymbol n)
              (\boldsymbol n\!\cdot\!\boldsymbol V)\bigr]/r^4

    Parameters
    ----------
    R, V : array_like, shape (3,) or (3, N)
        Relative position and velocity, code units.

    Returns
    -------
    ndarray, shape (5,) or (5, N)
    """
    r, n = _position(R, "field_rate_components")
    V = np.asarray(V, dtype=float)
    if V.shape != n.shape:
        raise ValueError(
            f"field_rate_components: V has shape {V.shape}, expected {n.shape}")
    radial_speed = np.sum(n * V, axis=0) if V.ndim > 1 else n @ V
    return (-6.0 * _outer_components(V, n)
            + 15.0 * radial_speed * _outer_components(n, n)) / r**4


def tidal_tensor(R) -> np.ndarray:
    r"""Full unit-mass tidal tensor :math:`(\delta_{ij}-3n_in_j)/r^3`.

    For checks: its projection is :func:`field_components`, it is traceless,
    and its eigenvalues times :math:`r^3` are :math:`(-2, 1, 1)`.

    Returns
    -------
    ndarray, shape (3, 3) or (3, 3, N)
    """
    r, n = _position(R, "tidal_tensor")
    eye = np.eye(3).reshape((3, 3) + (1,) * (n.ndim - 1))
    return (eye - 3.0 * n[:, None] * n[None, :]) / r**3

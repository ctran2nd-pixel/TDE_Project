"""Invariant structures of the nonlinear tides (bintides.invariants).

Each structural claim in the module docstring is checked independently here:
the trace structures are evaluated by explicit Cartesian loops, rotation
invariance with finite rotations, and the channel count by a rank computation.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bintides import invariants as inv
from bintides.stf import BASIS

rng = np.random.default_rng(20261020)


def tensors(u):
    return np.einsum("na,aij->nij", u, BASIS)


def random_symmetric3(n):
    k = rng.normal(size=(n, n, n))
    return sum(np.transpose(k, p) for p in itertools.permutations(range(3))) / 6


def random_quartic(n):
    return rng.normal(size=(n,) * 4), rng.normal(size=(n,) * 4)


def explicit_v4(a, b, u):
    """V4 by explicit loops over ordered labels, with numpy traces only."""
    U = tensors(u)
    n = len(U)
    total = 0.0
    for i, j, k, l in itertools.product(range(n), repeat=4):
        total += a[i, j, k, l] * np.trace(U[i] @ U[j]) * np.trace(U[k] @ U[l])
        total += b[i, j, k, l] * np.trace(U[i] @ U[j] @ U[k] @ U[l])
    return total / 24.0


# ----------------------------------------------------------------------
# cubic
# ----------------------------------------------------------------------
def test_cubic_table_symmetric_and_known_value():
    T = inv.CUBIC
    for p in itertools.permutations(range(3)):
        assert np.max(np.abs(np.transpose(T, p) - T)) < 1e-15
    assert T[0, 0, 0] == pytest.approx(1 / np.sqrt(6), rel=1e-14)   # tr(B0^3) = 1/sqrt6
    assert inv.cubic_rotation_residual(T) < 1e-14


def test_cubic_energy_matches_cartesian_loops():
    for n in (1, 2, 4):
        k = random_symmetric3(n)
        u = rng.normal(size=(n, 5))
        U = tensors(u)
        direct = sum(k[i, j, l] * np.trace(U[i] @ U[j] @ U[l])
                     for i, j, l in itertools.product(range(n), repeat=3)) / 6
        assert inv.cubic_energy(k, u) == pytest.approx(direct, rel=1e-13, abs=1e-15)


def test_cubic_energy_rotation_invariant():
    k = random_symmetric3(3)
    u = rng.normal(size=(3, 5))
    R = Rotation.random(random_state=1).as_matrix()
    u_rot = np.einsum("aij,nij->na", BASIS, R @ tensors(u) @ R.T)
    assert inv.cubic_energy(k, u_rot) == pytest.approx(inv.cubic_energy(k, u), rel=1e-12)


# ----------------------------------------------------------------------
# quartic structures
# ----------------------------------------------------------------------
def test_structures_match_their_definitions():
    A, B, C, D = (BASIS[i] for i in (0, 2, 3, 1))
    idx = (0, 2, 3, 1)
    expect = [np.trace(A @ B) * np.trace(C @ D), np.trace(A @ C) * np.trace(B @ D),
              np.trace(A @ D) * np.trace(B @ C), np.trace(A @ B @ C @ D),
              np.trace(A @ B @ D @ C), np.trace(A @ C @ B @ D)]
    for k in range(6):
        assert inv.QUARTIC_STRUCTURES[(k,) + idx] == pytest.approx(expect[k], abs=1e-15)
    # random tensors through the multilinear structure
    w = rng.normal(size=(4, 5))
    A, B, C, D = tensors(w)
    got = np.einsum("kabcd,a,b,c,d->k", inv.QUARTIC_STRUCTURES, *w)
    expect = [np.trace(A @ B) * np.trace(C @ D), np.trace(A @ C) * np.trace(B @ D),
              np.trace(A @ D) * np.trace(B @ C), np.trace(A @ B @ C @ D),
              np.trace(A @ B @ D @ C), np.trace(A @ C @ B @ D)]
    assert np.allclose(got, expect, rtol=1e-12, atol=1e-14)


def test_structures_invariant_and_rank_five():
    for k in range(6):
        assert inv.quartic_rotation_residual(inv.QUARTIC_STRUCTURES[k]) < 1e-13
    eig = np.linalg.eigvalsh(inv.QUARTIC_GRAM)
    assert np.sum(eig > 1e-10 * eig.max()) == 5
    assert inv.cayley_hamilton_residual() < 1e-14


def test_cayley_hamilton_on_random_traceless_matrices():
    w = rng.normal(size=(4, 5))
    A, B, C, D = tensors(w)
    lhs = np.trace(A @ B @ C @ D) + np.trace(A @ B @ D @ C) + np.trace(A @ C @ B @ D)
    rhs = 0.5 * (np.trace(A @ B) * np.trace(C @ D) + np.trace(A @ C) * np.trace(B @ D)
                 + np.trace(A @ D) * np.trace(B @ C))
    assert lhs == pytest.approx(rhs, rel=1e-12)
    assert np.trace(A @ A @ A @ A) == pytest.approx(0.5 * np.trace(A @ A) ** 2, rel=1e-12)


def test_projection_recovers_coefficients_and_flags_non_invariant():
    c = rng.normal(size=6)
    block = np.einsum("k,kabcd->abcd", c, inv.QUARTIC_STRUCTURES)
    got, rest = inv.project_quartic(block)
    assert rest < 1e-13
    rebuilt = np.einsum("k,kabcd->abcd", got, inv.QUARTIC_STRUCTURES)
    assert np.max(np.abs(rebuilt - block)) < 1e-13
    noise = rng.normal(size=(5, 5, 5, 5))
    _, rest = inv.project_quartic(block + 1e-3 * noise)
    assert rest > 1e-5


# ----------------------------------------------------------------------
# energy, canonical form, dense tensor
# ----------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3])
def test_quartic_energy_matches_loops_and_dense(n):
    a, b = random_quartic(n)
    u = rng.normal(size=(n, 5))
    v = inv.quartic_energy(a, b, u)
    assert v == pytest.approx(explicit_v4(a, b, u), rel=1e-12)
    K = inv.quartic_dense(a, b)
    flat = u.ravel()
    assert np.einsum("ijkl,i,j,k,l->", K, flat, flat, flat, flat) / 24 == pytest.approx(v, rel=1e-12)
    for p in itertools.permutations(range(4)):
        assert np.max(np.abs(np.transpose(K, p) - K)) < 1e-12 * np.max(np.abs(K))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_canonical_form_preserves_energy_and_is_idempotent(n):
    a, b = random_quartic(n)
    ca, cb = inv.canonical_quartic(a, b)
    assert inv.is_canonical(ca, cb)
    for _ in range(3):
        u = rng.normal(size=(n, 5))
        assert inv.quartic_energy(ca, cb, u) == pytest.approx(inv.quartic_energy(a, b, u), rel=1e-12)
    ca2, cb2 = inv.canonical_quartic(ca, cb)
    assert np.max(np.abs(ca2 - ca)) < 1e-14 and np.max(np.abs(cb2 - cb)) < 1e-14


def test_fully_symmetric_b_moves_into_a():
    n = 2
    s = rng.normal(size=(n,) * 4)
    s = sum(np.transpose(s, p) for p in itertools.permutations(range(4))) / 24
    ca1, cb1 = inv.canonical_quartic(np.zeros_like(s), s)
    ca2, cb2 = inv.canonical_quartic(0.5 * s, np.zeros_like(s))
    assert np.max(np.abs(ca1 - ca2)) < 1e-14 and np.max(np.abs(cb1)) < 1e-14 and np.max(np.abs(cb2)) < 1e-14


@pytest.mark.parametrize("n", [1, 2, 3])
def test_channel_count_is_rank_of_coefficient_map(n):
    """Rank of (a, b) -> dense K equals binom(N+3,4) + N^2(N^2-1)/6 (1, 7, 27)."""
    columns = []
    for which in (0, 1):
        for idx in itertools.product(range(n), repeat=4):
            a = np.zeros((n,) * 4)
            b = np.zeros((n,) * 4)
            (a if which == 0 else b)[idx] = 1.0
            columns.append(inv.quartic_dense(a, b).ravel())
    rank = np.linalg.matrix_rank(np.array(columns), tol=1e-10)
    assert rank == inv.quartic_parameter_count(n) == (1, 7, 27)[n - 1]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_dense_round_trip(n):
    ca, cb = inv.canonical_quartic(*random_quartic(n))
    ra, rb = inv.quartic_from_dense(inv.quartic_dense(ca, cb))
    scale = max(np.max(np.abs(ca)), np.max(np.abs(cb)))
    assert np.max(np.abs(ra - ca)) < 1e-11 * scale
    assert np.max(np.abs(rb - cb)) < 1e-11 * scale


def test_canonical_form_is_unique():
    """Equal potentials give equal canonical forms: the canonical map loses no information."""
    n = 3
    a, b = random_quartic(n)
    ca, cb = inv.canonical_quartic(a, b)
    # a different raw representation of the same potential
    s = rng.normal(size=(n,) * 4)
    s = sum(np.transpose(s, p) for p in itertools.permutations(range(4))) / 24
    a2 = a - 0.5 * s                                 # trade b_S for a + b_S/2 (Cayley-Hamilton)
    b2 = b + s
    da, db = inv.canonical_quartic(a2, b2)
    assert np.max(np.abs(da - ca)) < 1e-12 and np.max(np.abs(db - cb)) < 1e-12
    # number of free canonical parameters equals the channel count
    vecs = []
    for _ in range(80):
        ra, rb = inv.canonical_quartic(*random_quartic(n))
        vecs.append(np.concatenate([ra.ravel(), rb.ravel()]))
    assert np.linalg.matrix_rank(np.array(vecs), tol=1e-9) == inv.quartic_parameter_count(n)


def test_quartic_energy_rotation_invariant():
    a, b = random_quartic(3)
    u = rng.normal(size=(3, 5))
    R = Rotation.random(random_state=7).as_matrix()
    u_rot = np.einsum("aij,nij->na", BASIS, R @ tensors(u) @ R.T)
    assert inv.quartic_energy(a, b, u_rot) == pytest.approx(inv.quartic_energy(a, b, u), rel=1e-12)


def test_single_multiplet_has_one_invariant():
    """For N = 1 every quartic is alpha (u.u)^2 / 24 (tr A^4 = (tr A^2)^2 / 2)."""
    a, b = random_quartic(1)
    ca, cb = inv.canonical_quartic(a, b)
    assert abs(cb[0, 0, 0, 0]) < 1e-15
    u = rng.normal(size=(1, 5))
    assert inv.quartic_energy(a, b, u) == pytest.approx(ca[0, 0, 0, 0] * (u @ u.T)[0, 0] ** 2 / 24, rel=1e-12)

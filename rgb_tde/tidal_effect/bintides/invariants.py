r"""Rotational invariants of :math:`\ell=2` mode amplitudes, for the nonlinear tides.

Every intrinsic nonlinear term of a spherical star is a rotation-invariant
polynomial in the mode tensors :math:`U_n=\sum_a u_{na}B_a` (THEORY.md, Part II).
This module holds the invariant structures and the bookkeeping that turns
them into coefficient arrays, independent of how the coefficients are computed.

Cubic order
-----------
Three STF tensors have exactly one invariant, :math:`{\rm tr}(ABC)`, so

.. math:: V_3=\frac16\sum_{nmp}k_{nmp}\,{\rm tr}(U_nU_mU_p)
          =\frac16\sum k_{nmp}\,T_{abc}\,u_{na}u_{mb}u_{pc},
          \qquad T_{abc}={\rm tr}(B_aB_bB_c),

with :math:`k` fully symmetric. :data:`CUBIC` is :math:`T` (all 125 entries;
it is fully symmetric because ``tr`` is cyclic and the :math:`B_a` symmetric).

Quartic order
-------------
Four STF tensors have the six trace structures

.. math:: S_1={\rm tr}(AB){\rm tr}(CD),\ S_2={\rm tr}(AC){\rm tr}(BD),\
          S_3={\rm tr}(AD){\rm tr}(BC),\ S_4={\rm tr}(ABCD),\
          S_5={\rm tr}(ABDC),\ S_6={\rm tr}(ACBD),

(for symmetric matrices every other ordering of ``tr`` of four equals one of
:math:`S_{4,5,6}`), which span the five-dimensional space of SO(3)-invariant
4-linear forms on STF tensors: for traceless symmetric :math:`3\times3`
matrices the polarised Cayley--Hamilton identity

.. math:: S_4+S_5+S_6=\tfrac12\,(S_1+S_2+S_3)

is the single relation. The quartic potential is written

.. math:: V_4=\frac1{24}\sum_{nmpq}\Big[a_{nmpq}\,{\rm tr}(U_nU_m)\,{\rm tr}(U_pU_q)
          +b_{nmpq}\,{\rm tr}(U_nU_mU_pU_q)\Big],

summed over *ordered* radial labels, so repeated labels need no extra
factors. The representation is complete (every invariant quartic has one) but
not unique; :func:`canonical_quartic` makes it unique:

* ``a`` symmetric under :math:`n\leftrightarrow m`, :math:`p\leftrightarrow q`
  and :math:`(nm)\leftrightarrow(pq)` (the symmetries of ``tr tr``);
* ``b`` symmetric under the dihedral group of the trace (cyclic shifts and
  reversal of :math:`nmpq`);
* ``b`` has no fully symmetric part: by Cayley--Hamilton a fully symmetric
  :math:`b_S` contributes exactly what :math:`a\to a+\tfrac12 b_S` does, so it
  is moved into ``a``.

Two coefficient sets describe the same potential if and only if their
canonical forms agree; comparisons between methods are made that way, or by
evaluating :math:`V_4` at random amplitudes, never on raw arrays.

Per sorted radial multiset the number of independent channels is 1
(:math:`nnnn`), 1 (:math:`nnnm`), 3 (:math:`nnmm`), 3 (:math:`nnmp`) and 5
(:math:`nmpq`); for :math:`N` multiplets the total is
:math:`\binom{N+3}{4}+N^2(N^2-1)/6`, which the tests check against the rank
of the map from canonical ``(a, b)`` to the dense fourth-derivative tensor.
"""

from __future__ import annotations

import itertools

import numpy as np

from .stf import BASIS

# ----------------------------------------------------------------------
# cubic
# ----------------------------------------------------------------------
#: :math:`T_{abc}={\rm tr}(B_aB_bB_c)`, shape ``(5, 5, 5)``, fully symmetric.
CUBIC = np.einsum("aij,bjk,cki->abc", BASIS, BASIS, BASIS)
CUBIC.flags.writeable = False


def cubic_energy(k: np.ndarray, u: np.ndarray) -> float:
    r""":math:`V_3=\tfrac16\sum k_{nmp}{\rm tr}(U_nU_mU_p)` for amplitudes ``u`` of shape ``(N, 5)``."""
    return float(np.einsum("nmp,abc,na,mb,pc->", k, CUBIC, u, u, u) / 6.0)


def cubic_rotation_residual(k_block: np.ndarray) -> float:
    """Largest change of a ``(5, 5, 5)`` component block under the three rotation generators."""
    return _rotation_residual(k_block)


# ----------------------------------------------------------------------
# quartic structures
# ----------------------------------------------------------------------
def _quartic_structures() -> np.ndarray:
    B = BASIS
    pair = np.einsum("aij,bji->ab", B, B)                    # tr(B_a B_b) = delta_ab
    s = np.empty((6, 5, 5, 5, 5))
    s[0] = np.einsum("ab,cd->abcd", pair, pair)              # tr(AB) tr(CD)
    s[1] = np.einsum("ac,bd->abcd", pair, pair)              # tr(AC) tr(BD)
    s[2] = np.einsum("ad,bc->abcd", pair, pair)              # tr(AD) tr(BC)
    s[3] = np.einsum("aij,bjk,ckl,dli->abcd", B, B, B, B)    # tr(ABCD)
    s[4] = np.einsum("aij,bjk,dkl,cli->abcd", B, B, B, B)    # tr(ABDC)
    s[5] = np.einsum("aij,cjk,bkl,dli->abcd", B, B, B, B)    # tr(ACBD)
    return s


#: The six quartic trace structures as ``(6, 5, 5, 5, 5)`` component tensors,
#: in the order :math:`S_1,\dots,S_6` of the module docstring.
QUARTIC_STRUCTURES = _quartic_structures()
QUARTIC_STRUCTURES.flags.writeable = False

#: Gram matrix :math:`G_{kl}=S_k\cdot S_l` (Frobenius over the 625 entries); rank 5.
QUARTIC_GRAM = np.einsum("kabcd,labcd->kl", QUARTIC_STRUCTURES, QUARTIC_STRUCTURES)
QUARTIC_GRAM.flags.writeable = False
_GRAM_PINV = np.linalg.pinv(QUARTIC_GRAM, rcond=1e-12)


def cayley_hamilton_residual() -> float:
    r"""Largest entry of :math:`S_4+S_5+S_6-\tfrac12(S_1+S_2+S_3)`; zero to rounding."""
    s = QUARTIC_STRUCTURES
    return float(np.max(np.abs(s[3] + s[4] + s[5] - 0.5 * (s[0] + s[1] + s[2]))))


def project_quartic(block: np.ndarray) -> tuple[np.ndarray, float]:
    r"""Write a ``(5, 5, 5, 5)`` 4-linear form as :math:`\sum_k c_kS_k`.

    Returns the minimum-norm coefficients ``c`` (shape ``(6,)``) and the
    largest entry of the remainder ``block - sum_k c_k S_k``. A nonzero
    remainder means the block is not rotation invariant, which for a matched
    coefficient is an error rather than something to discard.
    """
    block = np.asarray(block, dtype=float)
    if block.shape != (5, 5, 5, 5):
        raise ValueError(f"expected a (5, 5, 5, 5) block, got {block.shape}")
    rhs = np.einsum("kabcd,abcd->k", QUARTIC_STRUCTURES, block)
    c = _GRAM_PINV @ rhs
    rest = block - np.einsum("k,kabcd->abcd", c, QUARTIC_STRUCTURES)
    return c, float(np.max(np.abs(rest)))


# ----------------------------------------------------------------------
# canonical (a, b)
# ----------------------------------------------------------------------
#: Index permutations (as axis orders) under which ``tr(U_nU_m) tr(U_pU_q)`` is unchanged.
A_SYMMETRY = ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2),
              (2, 3, 0, 1), (3, 2, 0, 1), (2, 3, 1, 0), (3, 2, 1, 0))
#: The dihedral group of ``tr(U_nU_mU_pU_q)``: cyclic shifts and reversal.
B_SYMMETRY = ((0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
              (3, 2, 1, 0), (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3))
_ALL_PERMUTATIONS = tuple(itertools.permutations(range(4)))


def _average(t: np.ndarray, group) -> np.ndarray:
    return sum(np.transpose(t, g) for g in group) / len(group)


def _check_square4(t: np.ndarray, name: str) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if t.ndim != 4 or len(set(t.shape)) != 1:
        raise ValueError(f"{name} must have shape (N, N, N, N), got {t.shape}")
    return t


def canonical_quartic(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""The unique representative of the quartic potential defined by ``(a, b)``.

    Symmetrises ``a`` and ``b`` over their invariance groups and moves the
    fully symmetric part :math:`b_S` of ``b`` into ``a`` as
    :math:`a\to a+\tfrac12 b_S` (Cayley--Hamilton). Idempotent.
    """
    a = _average(_check_square4(a, "a"), A_SYMMETRY)
    b = _average(_check_square4(b, "b"), B_SYMMETRY)
    if a.shape != b.shape:
        raise ValueError(f"a and b differ in shape: {a.shape} vs {b.shape}")
    b_sym = _average(b, _ALL_PERMUTATIONS)
    return a + 0.5 * b_sym, b - b_sym


def is_canonical(a: np.ndarray, b: np.ndarray, rtol: float = 1e-12) -> bool:
    """Whether ``(a, b)`` already equals :func:`canonical_quartic` of itself."""
    ca, cb = canonical_quartic(a, b)
    scale = max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-300)
    return bool(np.max(np.abs(ca - a)) <= rtol * scale and np.max(np.abs(cb - b)) <= rtol * scale)


def _pair_traces(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``S_nm = tr(U_n U_m)`` and ``P_nm = U_n U_m`` for tensors ``U`` of shape ``(N, 3, 3)``."""
    P = np.einsum("nij,mjk->nmik", U, U)
    return np.einsum("nmii->nm", P), P


def quartic_energy(a: np.ndarray, b: np.ndarray, u: np.ndarray) -> float:
    r""":math:`V_4` of the module docstring for amplitudes ``u`` of shape ``(N, 5)``."""
    U = np.einsum("na,aij->nij", np.asarray(u, dtype=float), BASIS)
    S, P = _pair_traces(U)
    tt = np.einsum("nmpq,nm,pq->", a, S, S)
    t4 = np.einsum("nmpq,nmij,pqji->", b, P, P)
    return float((tt + t4) / 24.0)


# ----------------------------------------------------------------------
# dense fourth-derivative tensor (small N: cross-checks and the reference format)
# ----------------------------------------------------------------------
def quartic_dense(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""The fully symmetric :math:`K` with :math:`V_4=\tfrac1{24}K_{IJKL}u_Iu_Ju_Ku_L`.

    Shape ``(5N,)*4`` with :math:`I=5n+a` (C order, the reference package's
    flattening). :math:`K` is the fourth derivative of :math:`V_4`, with no
    factorial. Memory grows as :math:`(5N)^4`; meant for :math:`N\lesssim4`.
    """
    a = _check_square4(a, "a")
    b = _check_square4(b, "b")
    n = a.shape[0]
    s = QUARTIC_STRUCTURES
    F = (np.einsum("nmpq,abcd->nambpcqd", a, s[0])
         + np.einsum("nmpq,abcd->nambpcqd", b, s[3])).reshape((5 * n,) * 4)
    return _average(F, _ALL_PERMUTATIONS)


def quartic_from_dense(K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Canonical ``(a, b)`` of a fully symmetric, rotation-invariant dense :math:`K`.

    Every ordered radial block :math:`K_{n\cdot m\cdot p\cdot q\cdot}` is
    projected onto :math:`S_1..S_6`; the structures that pair or order the
    labels differently are relabelled into ``a`` (pairings) and ``b``
    (trace orders), and the result is made canonical. Raises if a block is
    not invariant.
    """
    K = np.asarray(K, dtype=float)
    if K.ndim != 4 or len(set(K.shape)) != 1 or K.shape[0] % 5:
        raise ValueError(f"dense quartic must have shape (5N,)*4, got {K.shape}")
    n = K.shape[0] // 5
    blocks = K.reshape(n, 5, n, 5, n, 5, n, 5).transpose(0, 2, 4, 6, 1, 3, 5, 7)
    scale = max(float(np.max(np.abs(K))), 1e-300)
    c = np.empty((6, n, n, n, n))
    for idx in itertools.product(range(n), repeat=4):
        coef, rest = project_quartic(blocks[idx])
        if rest > 1e-9 * scale:
            raise ValueError(f"block {idx} is not rotation invariant (remainder {rest:.3e})")
        c[(slice(None),) + idx] = coef
    # Relabel each structure into tr(U_iU_j)tr(U_kU_l) or tr(U_iU_jU_kU_l):
    #   S2(nmpq) = tr(U_nU_p)tr(U_mU_q)  ->  a[i,j,k,l] += c2[i,k,j,l]
    #   S3(nmpq) = tr(U_nU_q)tr(U_mU_p)  ->  a[i,j,k,l] += c3[i,k,l,j]
    #   S5(nmpq) = tr(U_nU_mU_qU_p)      ->  b[i,j,k,l] += c5[i,j,l,k]
    #   S6(nmpq) = tr(U_nU_pU_mU_q)      ->  b[i,j,k,l] += c6[i,k,j,l]
    # (y = x.transpose(axes) has y[i0,i1,i2,i3] = x indexed with i_j on axis axes[j].)
    a = c[0] + c[1].transpose(0, 2, 1, 3) + c[2].transpose(0, 3, 1, 2)
    b = c[3] + c[4].transpose(0, 1, 3, 2) + c[5].transpose(0, 2, 1, 3)
    return canonical_quartic(a, b)


def quartic_parameter_count(n: int) -> int:
    r""":math:`\binom{N+3}{4}+N^2(N^2-1)/6`, the number of independent quartic channels."""
    from math import comb
    return comb(n + 3, 4) + n * n * (n * n - 1) // 6


# ----------------------------------------------------------------------
# rotation invariance
# ----------------------------------------------------------------------
def _generators() -> np.ndarray:
    """The three so(3) generators acting on STF components, ``(3, 5, 5)``."""
    out = np.empty((3, 5, 5))
    for k in range(3):
        L = np.zeros((3, 3))
        i, j = [(1, 2), (2, 0), (0, 1)][k]
        L[i, j], L[j, i] = -1.0, 1.0
        comm = np.einsum("ij,bjk->bik", L, BASIS) - np.einsum("bij,jk->bik", BASIS, L)
        out[k] = np.einsum("aij,bij->ab", BASIS, comm)
    return out


_GENERATORS = _generators()


def _rotation_residual(block: np.ndarray) -> float:
    block = np.asarray(block, dtype=float)
    worst = 0.0
    for g in _GENERATORS:
        change = np.zeros_like(block)
        for axis in range(block.ndim):
            change += np.moveaxis(np.tensordot(g, block, axes=([1], [axis])), 0, axis)
        worst = max(worst, float(np.max(np.abs(change))))
    return worst


def quartic_rotation_residual(block: np.ndarray) -> float:
    """Largest change of a ``(5, 5, 5, 5)`` component block under the rotation generators."""
    return _rotation_residual(block)

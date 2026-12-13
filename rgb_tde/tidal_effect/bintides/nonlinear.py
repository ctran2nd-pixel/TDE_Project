r"""The nonlinear stellar terms of the Hamiltonian (THEORY.md II.2).

For each body :math:`A` with :class:`~bintides.couplings.Couplings`, and its mode
tensors :math:`U_n=\sum_au_{na}B_a`,

.. math:: V_A=\frac16\sum k_{nmp}{\rm tr}(U_nU_mU_p)
          +\frac1{24}\sum\big[a_{nmpq}S_{nm}S_{pq}+b_{nmpq}{\rm tr}(U_nU_mU_pU_q)\big],
          \qquad S_{nm}={\rm tr}(U_nU_m),

.. math:: Q_A=\sum_nc_nU_n+\sum_{nm}\beta_{nm}{\rm STF}(U_nU_m),

and the Hamiltonian of Part I becomes :math:`H=H_{\rm lin}+\sum_AV_A` with
:math:`Q_A` in the tidal term. With :math:`P_{mp}=U_mU_p`,
:math:`F_n=\sum k_{nmp}P_{mp}`, :math:`G_{nm}=\sum a_{nmpq}S_{pq}` and
:math:`T_{nq}=\sum b_{nmpq}P_{mp}` (all symmetric where it matters, by the
symmetries of :math:`k` and the canonical :math:`a,b`):

.. math:: \frac{\partial V_A}{\partial u_{n\alpha}}=B_\alpha:\Big[\tfrac12F_n
          +\tfrac16\sum_mG_{nm}U_m+\tfrac16\sum_qT_{nq}U_q\Big],\qquad
          \frac{\partial(\tfrac12Q_A:\mathcal E_A)}{\partial u_{n\alpha}}
          =\tfrac12c_n\mathcal E_{A,\alpha}+\sum_m\beta_{nm}\,{\rm tr}(B_\alpha U_m\mathcal E_A)\cdot2\cdot\tfrac12 .

Every function here takes the stacked amplitudes of a :class:`~bintides.bodies.Binary`
(``(n_modes, 5)``; complex values are allowed, which the complex-step Hessian
uses) and is written for readability; the right-hand side in
:mod:`bintides.system` calls the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stf import BASIS


@dataclass(frozen=True, eq=False)
class _Block:
    rows: slice
    beta: np.ndarray
    kappa: np.ndarray
    a: np.ndarray | None
    b_matrix: np.ndarray | None        # b[n, m, p, q] as ((n q), (m p)) for one matrix product


class NonlinearModel:
    """The nonlinear terms of one binary: per-body couplings on the stacked mode rows."""

    def __init__(self, mode_slices, couplings):
        blocks = []
        for rows, c in zip(mode_slices, couplings):
            if c is None:
                continue
            n = c.n_modes
            bm = None
            if c.has_quartic:
                bm = np.ascontiguousarray(c.quartic_b.transpose(0, 3, 1, 2).reshape(n * n, n * n))
            blocks.append(_Block(rows=rows, beta=c.beta, kappa=c.kappa,
                                 a=c.quartic_a if c.has_quartic else None, b_matrix=bm))
        self.blocks = tuple(blocks)
        self.body_rows = tuple(mode_slices)

    # ------------------------------------------------------------------
    @staticmethod
    def tensors(u: np.ndarray) -> np.ndarray:
        return np.einsum("na,aij->nij", u, BASIS)

    @staticmethod
    def _components(M: np.ndarray) -> np.ndarray:
        """B_a : M along the last two axes."""
        return np.einsum("aij,...ij->...a", BASIS, M)

    def _pieces(self, blk: _Block, U: np.ndarray):
        P = np.einsum("nij,mjk->nmik", U, U)
        F = np.einsum("nmp,mpij->nij", blk.kappa, P)
        G = T = None
        if blk.a is not None:
            S = np.einsum("nmii->nm", P)
            G = np.einsum("nmpq,pq->nm", blk.a, S)
            n = U.shape[0]
            T = (blk.b_matrix @ P.reshape(n * n, 9)).reshape(n, n, 3, 3)
        return P, F, G, T

    # ------------------------------------------------------------------
    def potential(self, u: np.ndarray) -> np.ndarray:
        r""":math:`(V_3, V_4)` of each body, shape ``(2, 2)`` (zero rows for bodies without couplings)."""
        out = np.zeros((2, 2), dtype=np.result_type(u, float))
        for blk in self.blocks:
            U = self.tensors(u[blk.rows])
            P, F, G, T = self._pieces(blk, U)
            body = 0 if blk.rows == self.body_rows[0] else 1
            out[body, 0] = np.einsum("nij,nji->", U, F) / 6
            if G is not None:
                S = np.einsum("nmii->nm", P)
                out[body, 1] = (np.sum(S * G) + np.einsum("nqij,qnji->", T, P)) / 24
        return out

    def gradient(self, u: np.ndarray) -> np.ndarray:
        r""":math:`\partial(V_3+V_4)/\partial u`, shape ``(n_modes, 5)``."""
        out = np.zeros(u.shape, dtype=np.result_type(u, float))
        for blk in self.blocks:
            U = self.tensors(u[blk.rows])
            P, F, G, T = self._pieces(blk, U)
            M = 0.5 * F
            if G is not None:
                M = M + (np.einsum("nm,mij->nij", G, U) + np.einsum("nqij,qjk->nik", T, U)) / 6
            out[blk.rows] = self._components(0.5 * (M + M.swapaxes(-1, -2)))
        return out

    def quadrupole(self, u: np.ndarray) -> np.ndarray:
        r""":math:`\sum\beta_{nm}B_a:(U_nU_m)` of each body, shape ``(2, 5)``."""
        out = np.zeros((2, 5), dtype=np.result_type(u, float))
        for blk in self.blocks:
            U = self.tensors(u[blk.rows])
            body = 0 if blk.rows == self.body_rows[0] else 1
            out[body] = self._components(np.einsum("nm,nij,mjk->ik", blk.beta, U, U))
        return out

    def quadrupole_rate(self, u: np.ndarray, p: np.ndarray) -> np.ndarray:
        r""":math:`\tfrac{d}{dt}` of :meth:`quadrupole` at :math:`\dot u=p`: :math:`2\sum\beta_{nm}{\rm STF}(P_nU_m)`."""
        out = np.zeros((2, 5), dtype=np.result_type(u, p, float))
        for blk in self.blocks:
            U, Pt = self.tensors(u[blk.rows]), self.tensors(p[blk.rows])
            body = 0 if blk.rows == self.body_rows[0] else 1
            M = np.einsum("nm,nij,mjk->ik", blk.beta, Pt, U)
            out[body] = self._components(M + M.swapaxes(-1, -2))
        return out

    def field_force(self, u: np.ndarray, field: np.ndarray) -> np.ndarray:
        r""":math:`\partial(\tfrac12Q_2:\mathcal E)/\partial u_{n\alpha}=\sum_m\beta_{nm}{\rm tr}(B_\alpha U_m\mathcal E_A)`.

        ``field``: ``(2, 5)`` components of the field on each body. Shape ``(n_modes, 5)``.
        """
        out = np.zeros(u.shape, dtype=np.result_type(u, field, float))
        for blk in self.blocks:
            U = self.tensors(u[blk.rows])
            body = 0 if blk.rows == self.body_rows[0] else 1
            E = np.einsum("a,aij->ij", field[body], BASIS)
            out[blk.rows] = self._components(np.einsum("nm,mij,jk->nik", blk.beta, U, E))
        return out

    def hessian(self, u: np.ndarray, field: np.ndarray | None = None, step: float = 1e-30) -> np.ndarray:
        r"""Hessian of :math:`V_3+V_4` (plus :math:`\tfrac12Q_2:\mathcal E` if ``field`` is given),
        shape ``(5 n_modes, 5 n_modes)``, by complex steps of the exact polynomial gradient."""
        u = np.asarray(u, dtype=float)
        n = u.size
        H = np.empty((n, n))
        for j in range(n):
            du = np.zeros(n, dtype=complex)
            du[j] = 1j * step
            z = u + du.reshape(u.shape)
            g = self.gradient(z)
            if field is not None:
                g = g + self.field_force(z, field)
            H[:, j] = np.imag(g).ravel() / step
        return 0.5 * (H + H.T)


# ----------------------------------------------------------------------
# validity measures (THEORY.md II.6)
# ----------------------------------------------------------------------
def nonlinearity_ratios(model: NonlinearModel, omega: np.ndarray, u: np.ndarray) -> dict:
    r""":math:`\eta_3=|V_3|/V_2`, :math:`\eta_4=|V_4|/V_2` per body and the per-mode force ratio
    :math:`|\partial(V_3+V_4)/\partial u_n|/(\omega_n^2|u_n|)`."""
    V = model.potential(u)
    V2 = np.zeros(2)
    for k, rows in enumerate(model.body_rows):
        V2[k] = 0.5 * np.sum(omega[rows, None]**2 * u[rows]**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.where(V2[:, None] > 0, np.abs(V) / V2[:, None], 0.0)
        g = np.linalg.norm(model.gradient(u), axis=1)
        restoring = omega**2 * np.linalg.norm(u, axis=1)
        force = np.where(restoring > 0, g / restoring, 0.0)
    return {"eta3": eta[:, 0], "eta4": eta[:, 1], "force_ratio": force}

r"""Shared data types that flow between the stages.

Keeping these in one small module, with no physics in it, is what lets the
Newtonian and Kerr backends be genuinely interchangeable: the response layer
consumes an :class:`OrbitSolution` and a :class:`TidalField` and never learns
which backend produced them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The independent components of a symmetric tensor for an equatorial orbit.
#: ``E_xz = E_yz = 0`` because the orbit stays in the plane, and ``E_yx = E_xy``
#: by symmetry, so these four determine the rest.
COMPONENTS: tuple[tuple[int, int], ...] = ((0, 0), (1, 1), (2, 2), (0, 1))


@dataclass(frozen=True)
class OrbitSolution:
    r"""A sampled centre-of-mass trajectory, in black hole units.

    Attributes
    ----------
    tau : ndarray, shape (N,)
        The evolution parameter, increasing and symmetric about pericentre at
        ``tau = 0``. Proper time for a Kerr geodesic, coordinate time for a
        Newtonian orbit. The response layer integrates against this, which is
        correct in both cases because the tidal field is expressed in the star's
        own frame.
    R, Phi : ndarray, shape (N,)
        Orbital radius and azimuth.
    Rdot, phidot : ndarray, shape (N,)
        Derivatives with respect to ``tau``.
    Psi, psidot : ndarray, shape (N,)
        The angle that orients the tidal bulge in the star's frame: the Marck
        rotation angle for Kerr, and simply ``Phi`` for a Newtonian orbit. Having
        one name for it is what lets the two tidal tensors share a structure.
    Rp, spin, energy, carter : float
        The parameters that generated this solution, carried along so that
        results can never be separated from the inputs that produced them.
    kind : str
        ``"newtonian"`` or ``"kerr"``.
    """

    tau: np.ndarray
    R: np.ndarray
    Phi: np.ndarray
    Rdot: np.ndarray
    phidot: np.ndarray
    Psi: np.ndarray
    psidot: np.ndarray
    Rp: float
    spin: float
    energy: float
    carter: float
    kind: str
    #: Coordinate time along the orbit; equals ``tau`` for a Newtonian orbit.
    coord_t: np.ndarray | None = None
    #: ``dt/dtau``; unity for a Newtonian orbit.
    tdot: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.tau)
        for name in ("R", "Phi", "Rdot", "phidot", "Psi", "psidot"):
            arr = getattr(self, name)
            if np.shape(arr) != (n,):
                raise ValueError(
                    f"OrbitSolution.{name} has shape {np.shape(arr)}, expected "
                    f"({n},) to match tau")
        if not np.all(np.diff(self.tau) > 0):
            raise ValueError("tau must be strictly increasing")

    @property
    def N(self) -> int:
        return len(self.tau)

    @property
    def dtau(self) -> float:
        """Grid spacing. Raises if the grid is non-uniform."""
        d = np.diff(self.tau)
        if not np.allclose(d, d[0], rtol=1e-10):
            raise ValueError("orbit grid is non-uniform")
        return float(d[0])

    @property
    def i_pericentre(self) -> int:
        return int(np.argmin(np.abs(self.tau)))

    def summary(self) -> str:
        return "\n".join([
            f"orbit         : {self.kind}",
            f"R_p           : {self.Rp:.6f} GM/c^2",
            f"spin a        : {self.spin:+.4f}",
            f"E, Q          : {self.energy:.6f}, {self.carter:.6f}",
            f"grid          : N={self.N}, |tau| <= {self.tau.max():.4g}",
            f"R range       : {self.R.min():.4f} to {self.R.max():.4g}",
        ])


@dataclass(frozen=True)
class TidalField:
    r"""The external tidal tensor and its rate of change, in the star's frame.

    Attributes
    ----------
    E, dEdt : ndarray, shape (3, 3, N)
        :math:`\mathcal E_{ij}` and :math:`\dd\mathcal E_{ij}/\dd\tau`, in black
        hole units where they have dimensions of inverse time squared.
    orbit : OrbitSolution
        The trajectory this field was computed along.

    Notes
    -----
    ``dEdt`` is differentiated analytically rather than numerically. The field
    varies by orders of magnitude across an encounter, and finite differences on
    the same grid quietly lose accuracy exactly where it matters, near
    pericentre.
    """

    E: np.ndarray
    dEdt: np.ndarray
    orbit: OrbitSolution

    def __post_init__(self) -> None:
        want = (3, 3, self.orbit.N)
        for name in ("E", "dEdt"):
            if np.shape(getattr(self, name)) != want:
                raise ValueError(
                    f"TidalField.{name} has shape {np.shape(getattr(self, name))}, "
                    f"expected {want}")

    # ------------------------------------------------------------------
    # the free checks
    # ------------------------------------------------------------------
    def max_asymmetry(self) -> float:
        r"""Largest :math:`|\mathcal E_{ij}-\mathcal E_{ji}|`. Must be zero."""
        return float(np.max(np.abs(self.E - np.transpose(self.E, (1, 0, 2)))))

    def max_trace(self) -> float:
        r"""Largest :math:`|{\rm tr}\,\mathcal E|` relative to :math:`\|\mathcal E\|`.

        A vacuum tidal tensor is traceless. This costs one line and catches a
        surprising share of algebra errors -- including in the Kerr case, where
        the cancellation involves the relativistic enhancement factor and is far
        from obvious by eye.
        """
        trace = self.E[0, 0] + self.E[1, 1] + self.E[2, 2]
        return float(np.max(np.abs(trace)) / (np.max(np.abs(self.E)) + 1e-300))

    def eigenvalues(self) -> np.ndarray:
        r"""Sorted eigenvalues of :math:`\mathcal E_{ij}`, scaled by :math:`R^3`.

        Shape ``(N, 3)``. Scaling by :math:`R^3` removes the overall
        :math:`1/R^3` falloff so the structure is directly readable.

        The expected structure is backend-dependent, which is why this returns
        the values rather than an error:

        * Newtonian: :math:`(-2,\,1,\,1)` -- one stretch along the line to the
          black hole, two equal squeezes across it.
        * Kerr: :math:`(1-3F,\ 1,\ 1+3\mathcal K/r^2)` with
          :math:`F=(r^2+\mathcal K)/r^2`, which reduces to the Newtonian triple
          as :math:`\mathcal K/r^2\to0`. The degeneracy between the two
          transverse directions is broken by the frame dragging and the orbital
          angular momentum.

        In both cases the three sum to zero, which :meth:`max_trace` already
        checks independently.
        """
        out = np.empty((self.orbit.N, 3))
        for i in range(self.orbit.N):
            out[i] = np.sort(np.linalg.eigvalsh(self.E[:, :, i])) * self.orbit.R[i] ** 3
        return out

    def eigenvalue_error(self, expected: np.ndarray | None = None) -> float:
        r"""Largest deviation of :math:`R^3\lambda_i` from ``expected``.

        Defaults to the Newtonian triple :math:`(-2,1,1)`; pass the Kerr
        expectation explicitly for a relativistic field. See :meth:`eigenvalues`.
        """
        if expected is None:
            expected = np.array([-2.0, 1.0, 1.0])
        expected = np.atleast_2d(np.asarray(expected, dtype=float))
        return float(np.max(np.abs(self.eigenvalues() - expected)))

    def check(self, atol: float = 1e-10) -> None:
        """Raise if any of the three identities above fails."""
        problems = []
        if self.max_asymmetry() > atol:
            problems.append(f"asymmetric part {self.max_asymmetry():.2e}")
        if self.max_trace() > atol:
            problems.append(f"trace/|E| = {self.max_trace():.2e}")
        if problems:
            raise ValueError("tidal field failed its identities: " + "; ".join(problems))

"""Cubic and quartic couplings for retained quadrupole mode multiplets.

Each radial mode has a canonical STF tensor ``U_n = u[n,a] BASIS[a]``.
Its kinetic energy is ``dot(U_n):dot(U_n)/2``.  This module uses

    V_3 = (1/6) sum_nmp kappa[n,m,p] tr(U_n U_m U_p)
    V_4 = (1/24) sum_ijkl quartic[i,j,k,l] u_i u_j u_k u_l
    Q_2 = sum_nm beta[n,m] STF(U_n U_m)
    V_tide,2 = (1/2) E:Q_2.

``quadrupole`` returns Q_2 only.  The linear quadrupole remains in system.py.
The same beta must be used in the observable, mode force and orbital force.
The quadratic physical quadrupole follows exactly from material mass
conservation.  The intrinsic cubic kappa requires an independent stellar
fluid calculation or explicitly specified model coefficients.

The indices of ``quartic`` flatten ``u[n,a]`` in C order.  Keeping all five
STF components allows distinct angular channels between radial multiplets.
An optional quartic tensor extends the material-energy expansion to fourth
order.  The physical Newtonian mass quadrupole remains exactly quadratic in
material displacement.  These terms do not supply other angular degrees,
dissipation or a nonlinear disruption prescription.  Quartic matching does
not by itself guarantee a potential bounded below.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .star import Star
from .tensors import BASIS


CONVENTION = "canonical-unit-inertia-unit-STF-kappa-trace-1over6-beta-Q2-v1"
QUARTIC_CONVENTION = "canonical-unit-inertia-flatten-n-STF-component-quartic-1over24-v1"
ARCHIVE_VERSION = 2


def _rotation_generators():
    """Infinitesimal rotations of the unit-normalized STF components."""
    result = []
    for axis in np.eye(3):
        x, y, z = axis
        generator = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        commutator = generator @ BASIS - BASIS @ generator
        result.append(np.einsum("aij,bij->ab", BASIS, commutator))
    return np.asarray(result)


_ROTATIONS = _rotation_generators()
_TRIPLE = np.einsum("aij,bjk,cki->abc", BASIS, BASIS, BASIS)


def _quartic_rotation_residual(quartic, count):
    """Maximum infinitesimal SO(3) violation in a fourth derivative tensor."""
    if not quartic.size:
        return 0.0
    shaped = quartic.reshape((count, 5) * 4)
    residual = 0.0
    for generator in _ROTATIONS:
        variation = np.zeros_like(shaped)
        for axis in (1, 3, 5, 7):
            moved = np.moveaxis(shaped, axis, -1)
            rotated = np.einsum("...b,ba->...a", moved, generator)
            variation += np.moveaxis(rotated, -1, axis)
        residual = max(residual, float(np.max(np.abs(variation))))
    return residual


def _trapezoid(values, coordinate, axis=-1):
    """Preserve repeated interface coordinates, as in the model converter."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(values, x=coordinate, axis=axis)
    return np.trapz(values, x=coordinate, axis=axis)


def _stf(tensor):
    symmetric = 0.5 * (tensor + np.swapaxes(tensor, -1, -2))
    return symmetric - np.eye(3) * np.trace(
        symmetric, axis1=-2, axis2=-1
    )[..., None, None] / 3


def stellar_fingerprint(star: Star) -> str:
    """Hash the physical background, mode order, eigenfunctions and norm.

    A coefficient file cannot be silently applied to a different retained
    mode set or eigenfunction normalization.  Names and disruption metadata
    are excluded because they do not determine these canonical couplings.
    """
    star.validate()
    digest = hashlib.sha256(CONVENTION.encode("ascii"))
    for name in (
        "mass", "radius", "omega", "n_pg", "N", "D", "r", "rho", "xi_r", "xi_h"
    ):
        value = np.ascontiguousarray(getattr(star, name), dtype="<f8")
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def quadratic_quadrupole_from_star(star: Star) -> np.ndarray:
    """Compute beta from the supplied real quadrupole eigenfunctions.

    With normalized real harmonics, the canonical radial functions are
    ``f_n = phase(D_n) xi_r,n / sqrt(M N_n)`` and analogously ``h_n``.
    The physical radial coordinate is ``s = R star.r``.  The angular
    integrals reduce exactly to

        beta_nm = integral rho s**2 / 7 *
                  [4 f_n f_m + 6(f_n h_m+h_n f_m) + 30 h_n h_m] ds.

    There is no division by the tidal overlap.  A zero-overlap mode retains
    its eigenfunction with phase +1 and can couple through nonlinear terms.
    Only the radial integral is discretized.
    """
    star.validate()
    count = len(star.omega)
    if count == 0:
        return np.empty((0, 0), dtype=float)
    phase = np.where(star.D < 0, -1.0, 1.0)
    scale = phase / np.sqrt(star.mass * star.N)
    radial = star.xi_r * scale[:, None]
    horizontal = star.xi_h * scale[:, None]
    physical_radius = star.radius * star.r
    weight = star.rho * physical_radius**2 / 7
    beta = np.empty((count, count), dtype=float)
    # Row-wise integration avoids an n_modes**2 * n_grid temporary.
    for n in range(count):
        integrand = weight * (
            4 * radial[n] * radial[n:]
            + 6 * (radial[n] * horizontal[n:] + horizontal[n] * radial[n:])
            + 30 * horizontal[n] * horizontal[n:]
        )
        beta[n, n:] = _trapezoid(integrand, physical_radius, axis=-1)
        beta[n:, n] = beta[n, n:]
    return beta


@dataclass(frozen=True)
class NonlinearCouplings:
    """Symmetric canonical coefficients for one specific retained star model.

    Use ``from_star`` for supplied intrinsic coefficients, ``zeros`` for an
    exact linear control, or ``load(path, star)`` for a fingerprint-checked
    archive.  Arrays are copied and made read-only after validation.
    """

    kappa: np.ndarray
    beta: np.ndarray
    fingerprint: str
    provenance: str = ""
    quartic: np.ndarray | None = None

    def __post_init__(self):
        for name in ("kappa", "beta"):
            original = getattr(self, name)
            if np.iscomplexobj(original):
                raise ValueError("Nonlinear coefficients must be real")
            value = np.array(original, dtype=float, copy=True)
            if not np.all(np.isfinite(value)):
                raise ValueError("Nonlinear coefficients must be finite")
            object.__setattr__(self, name, value)
        if self.beta.ndim != 2 or self.beta.shape[0] != self.beta.shape[1]:
            raise ValueError("beta must be a square radial-mode matrix")
        count = self.beta.shape[0]
        if self.kappa.shape != (count, count, count):
            raise ValueError("kappa must have shape (n_modes, n_modes, n_modes)")
        # The two transpositions generate all permutations of three indices.
        for value, transpose in (
            (self.beta, self.beta.T),
            (self.kappa, self.kappa.swapaxes(0, 1)),
            (self.kappa, self.kappa.swapaxes(1, 2)),
        ):
            if not np.allclose(value, transpose, rtol=1e-12, atol=0):
                raise ValueError("kappa and beta must be symmetric in their radial indices")
        if self.quartic is not None:
            if np.iscomplexobj(self.quartic):
                raise ValueError("Quartic coefficients must be real")
            quartic = np.array(self.quartic, dtype=float, copy=True)
            if quartic.shape != (5 * count,) * 4:
                raise ValueError("quartic must have shape (5*n_modes,)*4")
            if not np.all(np.isfinite(quartic)):
                raise ValueError("Quartic coefficients must be finite")
            scale = float(np.max(np.abs(quartic))) if quartic.size else 0.0
            for axis in range(3):
                if not np.allclose(
                    quartic, quartic.swapaxes(axis, axis + 1),
                    rtol=1e-12, atol=1e-14 * scale,
                ):
                    raise ValueError("quartic must be fully permutation symmetric")
            if scale and _quartic_rotation_residual(quartic, count) > 1e-9 * scale:
                raise ValueError("quartic must be rotationally invariant in the STF components")
            quartic.setflags(write=False)
            object.__setattr__(self, "quartic", quartic)
        object.__setattr__(self, "_has_quartic", self.quartic is not None and bool(np.any(self.quartic)))
        if (
            not isinstance(self.fingerprint, str)
            or len(self.fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in self.fingerprint)
        ):
            raise ValueError("fingerprint must be a lowercase SHA-256 stellar fingerprint")
        if not isinstance(self.provenance, str):
            raise ValueError("provenance must be text")
        self.kappa.setflags(write=False)
        self.beta.setflags(write=False)

    @property
    def n_modes(self) -> int:
        return self.beta.shape[0]

    @property
    def is_zero(self) -> bool:
        return not np.any(self.kappa) and not np.any(self.beta) and not self.has_quartic

    @property
    def has_quartic(self) -> bool:
        """Whether a nonzero fourth-order material potential is present."""
        return self._has_quartic

    @classmethod
    def from_star(cls, star: Star, kappa, beta=None, *, quartic=None, provenance=""):
        """Bind cubic and optional quartic coefficients to this exact star.

        Set kappa explicitly to zero for a model retaining only nonlinear
        tidal driving and the physical quadrupole correction.  Such a model
        is not a complete intrinsic fluid response.  Quartic tensors use
        flattened canonical indices and include no 1/24 symmetry factor.
        """
        fingerprint = stellar_fingerprint(star)
        if beta is None:
            beta = quadratic_quadrupole_from_star(star)
        coefficients = cls(kappa, beta, fingerprint, provenance, quartic)
        coefficients.validate_for_star(star)
        return coefficients

    @classmethod
    def zeros(cls, star: Star):
        """Create the exact linear limit for this retained stellar model."""
        fingerprint = stellar_fingerprint(star)
        count = len(star.omega)
        return cls(
            np.zeros((count, count, count)), np.zeros((count, count)),
            fingerprint, "Exact linear control: both nonlinear vertices disabled."
        )

    def validate_for_star(self, star: Star) -> None:
        """Reject coefficients matched to another background or mode selection."""
        if len(star.omega) != self.n_modes or stellar_fingerprint(star) != self.fingerprint:
            raise ValueError(
                "Nonlinear coupling fingerprint does not match the star, retained modes, "
                "or eigenfunction normalization"
            )

    def save(self, path) -> Path:
        """Save a self-describing, pickle-free coefficient archive."""
        path = Path(path)
        with path.open("wb") as handle:
            np.savez_compressed(
                handle,
                archive_version=np.asarray(ARCHIVE_VERSION, dtype=np.int64),
                convention=np.asarray(CONVENTION),
                fingerprint=np.asarray(self.fingerprint),
                provenance=np.asarray(self.provenance),
                kappa=self.kappa,
                beta=self.beta,
                quartic_convention=np.asarray(QUARTIC_CONVENTION),
                quartic=np.empty((0,)) if self.quartic is None else self.quartic,
            )
        return path

    @classmethod
    def load(cls, path, star: Star):
        """Load coefficients only after checking the canonical convention and star."""
        with np.load(path, allow_pickle=False) as data:
            required = {
                "archive_version", "convention", "fingerprint", "provenance", "kappa", "beta"
            }
            if not required.issubset(data.files):
                raise ValueError("Nonlinear archive is missing required metadata or coefficients")
            if data["archive_version"].shape != () or data["archive_version"].item() not in (1, 2):
                raise ValueError("Unsupported nonlinear coupling archive version")
            version = int(data["archive_version"].item())
            for name in ("convention", "fingerprint", "provenance"):
                if data[name].shape != () or data[name].dtype.kind != "U":
                    raise ValueError(f"Nonlinear archive {name} must be scalar Unicode text")
            if data["convention"].item() != CONVENTION:
                raise ValueError("Nonlinear coefficient normalization convention does not match")
            quartic = None
            if version == 2:
                if not {"quartic", "quartic_convention"}.issubset(data.files):
                    raise ValueError("Version 2 archive is missing quartic metadata or coefficients")
                if (
                    data["quartic_convention"].shape != ()
                    or data["quartic_convention"].dtype.kind != "U"
                    or data["quartic_convention"].item() != QUARTIC_CONVENTION
                ):
                    raise ValueError("Quartic coefficient normalization convention does not match")
                if data["quartic"].shape != (0,):
                    quartic = data["quartic"]
            result = cls(
                data["kappa"], data["beta"], data["fingerprint"].item(),
                data["provenance"].item(), quartic,
            )
        result.validate_for_star(star)
        return result

    def _coordinates(self, u):
        if np.iscomplexobj(u):
            raise ValueError("Canonical mode coordinates must be real")
        value = np.asarray(u, dtype=float)
        if value.shape[-2:] != (self.n_modes, 5):
            raise ValueError("Canonical mode coordinates must have shape (..., n_modes, 5)")
        if not np.all(np.isfinite(value)):
            raise ValueError("Canonical mode coordinates must be finite")
        return value

    def cubic_gradient(self, u) -> np.ndarray:
        """Return dV_3/du, with the same (..., n_modes, 5) shape as u."""
        u = self._coordinates(u)
        if not np.any(self.kappa):
            return np.zeros_like(u)
        tensors = np.einsum("...na,aij->...nij", u, BASIS)
        gradient = 0.5 * np.einsum(
            "nmp,...mij,...pjk->...nik", self.kappa, tensors, tensors, optimize=True
        )
        return np.einsum("...nij,aij->...na", gradient, BASIS)

    def cubic_energy(self, u):
        """Return V_3, using Euler's identity for the cubic homogeneous potential."""
        u = self._coordinates(u)
        value = np.sum(u * self.cubic_gradient(u), axis=(-2, -1)) / 3
        return float(value) if value.ndim == 0 else value

    def quartic_gradient(self, u) -> np.ndarray:
        """Return dV_4/du = K_ijkl u_j u_k u_l / 6."""
        u = self._coordinates(u)
        if not self.has_quartic:
            return np.zeros_like(u)
        flat = u.reshape(u.shape[:-2] + (5 * self.n_modes,))
        gradient = np.einsum(
            "ijkl,...j,...k,...l->...i", self.quartic, flat, flat, flat,
            optimize=True,
        ) / 6
        return gradient.reshape(u.shape)

    def quartic_energy(self, u):
        """Return V_4 = K_ijkl u_i u_j u_k u_l / 24."""
        u = self._coordinates(u)
        value = np.sum(u * self.quartic_gradient(u), axis=(-2, -1)) / 4
        return float(value) if value.ndim == 0 else value

    def quartic_hessian(self, u) -> np.ndarray:
        """Return d²V_4/du_i du_j = K_ijkl u_k u_l / 2."""
        u = self._coordinates(u)
        size = 5 * self.n_modes
        if not self.has_quartic:
            return np.zeros(u.shape[:-2] + (size, size))
        flat = u.reshape(u.shape[:-2] + (size,))
        return np.einsum(
            "ijkl,...k,...l->...ij", self.quartic, flat, flat, optimize=True,
        ) / 2

    def intrinsic_gradient(self, u) -> np.ndarray:
        """Return d(V_3 + V_4)/du in canonical coordinates."""
        return self.cubic_gradient(u) + self.quartic_gradient(u)

    def intrinsic_energy(self, u):
        """Return V_3 + V_4 without mixing their Euler symmetry factors."""
        return self.cubic_energy(u) + self.quartic_energy(u)

    def intrinsic_hessian(self, u) -> np.ndarray:
        """Return d²(V_3 + V_4)/du² with flattened final component axes."""
        u = self._coordinates(u)
        size = 5 * self.n_modes
        cubic = np.einsum(
            "nmp,...pc,abc->...namb", self.kappa, u, _TRIPLE, optimize=True,
        ).reshape(u.shape[:-2] + (size, size))
        return cubic + self.quartic_hessian(u)

    def boundedness_report(self, *, random_samples=128, max_pair_dimension=400):
        """Assess the isolated stellar polynomial without replacing coefficients.

        For one radial multiplet, SO(3) invariance gives V4 = K0000 |u|⁴/24
        and its sign is decisive.  For several multiplets, a positive
        eigenvalue lower bound on the symmetric-pair matrix is sufficient
        for strict positivity of V4.  A negative evaluated quartic ray is
        sufficient to prove unboundedness.  Positive directional samples
        alone remain inconclusive.  The full binary's r -> 0 point-mass
        singularity and the validity of the displacement expansion are
        separate issues.
        """
        if (
            not isinstance(random_samples, (int, np.integer)) or random_samples < 0
            or not isinstance(max_pair_dimension, (int, np.integer))
            or max_pair_dimension < 0
        ):
            raise ValueError("Boundedness sampling and matrix limits must be nonnegative integers")
        report = {"scope": "isolated_stellar_polynomial"}
        size = 5 * self.n_modes
        if size == 0:
            return dict(report, status="empty_modes", method="no_retained_coordinates")
        if not self.has_quartic:
            if np.any(self.kappa):
                return dict(report, status="unbounded_cubic", method="nonzero_odd_cubic")
            return dict(report, status="harmonic_only", method="positive_harmonic_frequencies")

        scale = float(np.max(np.abs(self.quartic)))
        tolerance = 1e-11 * scale
        if self.n_modes == 1:
            coefficient = float(self.quartic[0, 0, 0, 0])
            identity = np.eye(5)
            invariant = coefficient / 3 * (
                np.einsum("ij,kl->ijkl", identity, identity)
                + np.einsum("ik,jl->ijkl", identity, identity)
                + np.einsum("il,jk->ijkl", identity, identity)
            )
            residual = float(np.max(np.abs(self.quartic - invariant)))
            # The finite residual comes from numerical matching.  This
            # bound covers every unit vector, since sum_i |u_i| <= sqrt(5).
            error_bound = 25 * residual
            report.update(
                method="single_multiplet_invariant",
                quartic_invariant_coefficient=coefficient / 24,
                quartic_invariant_residual_bound=error_bound / 24,
            )
            if coefficient - error_bound > tolerance:
                return dict(report, status="strictly_positive_quartic")
            if coefficient < -tolerance:
                return dict(
                    report, status="unbounded_quartic",
                    quartic_direction_coefficient=coefficient / 24,
                    negative_direction=[1., 0., 0., 0., 0.],
                )

        row, column = np.triu_indices(size)
        pair_dimension = len(row)
        report["quartic_pair_dimension"] = pair_dimension
        if pair_dimension <= max_pair_dimension:
            weight = np.where(row == column, 1.0, np.sqrt(2.0))
            matrix = self.quartic[
                row[:, None], column[:, None], row[None, :], column[None, :]
            ] * weight[:, None] * weight[None, :]
            eigenvalue = float(np.linalg.eigvalsh(matrix)[0])
            report["quartic_pair_min_eigenvalue"] = eigenvalue
            if eigenvalue > tolerance * max(1, pair_dimension):
                return dict(
                    report, status="strictly_positive_quartic",
                    method="positive_symmetric_pair_matrix",
                )

        rng = np.random.default_rng(0)
        directions = np.concatenate((np.eye(size), rng.normal(size=(random_samples, size))))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        values = np.asarray([
            np.einsum("ijkl,i,j,k,l", self.quartic, d, d, d, d, optimize=True)
            for d in directions
        ])
        index = int(np.argmin(values))
        report["quartic_direction_coefficient"] = float(values[index] / 24)
        report["evaluated_directions"] = len(directions)
        if values[index] < -tolerance:
            return dict(
                report, status="unbounded_quartic", method="negative_quartic_ray",
                negative_direction=directions[index].tolist(),
            )
        return dict(report, status="inconclusive", method="no_negative_ray_found")

    def quadrupole(self, u) -> np.ndarray:
        """Return only Q_2, with tensor shape (..., 3, 3)."""
        u = self._coordinates(u)
        if not np.any(self.beta):
            return np.zeros(u.shape[:-2] + (3, 3))
        tensors = np.einsum("...na,aij->...nij", u, BASIS)
        return _stf(np.einsum(
            "nm,...nij,...mjk->...ik", self.beta, tensors, tensors, optimize=True
        ))

    def tidal_gradient(self, u, Ecomponents) -> np.ndarray:
        """Return d(E:Q_2/2)/du for one star's external STF tidal field.

        Ecomponents has shape (..., 5), with batch axes broadcast against u.
        The dynamical force is the negative of this gradient.
        """
        u = self._coordinates(u)
        if np.iscomplexobj(Ecomponents):
            raise ValueError("Tidal components must be real")
        components = np.asarray(Ecomponents, dtype=float)
        if components.shape[-1:] != (5,) or not np.all(np.isfinite(components)):
            raise ValueError("Tidal components must be finite with shape (..., 5)")
        if not np.any(self.beta):
            shape = np.broadcast_shapes(u.shape[:-2], components.shape[:-1])
            return np.zeros(shape + (self.n_modes, 5))
        tensors = np.einsum("...na,aij->...nij", u, BASIS)
        field = np.einsum("...a,aij->...ij", components, BASIS)
        mixed = np.einsum("nm,...mij->...nij", self.beta, tensors, optimize=True)
        return np.einsum("...ij,...njk,aki->...na", field, mixed, BASIS, optimize=True)

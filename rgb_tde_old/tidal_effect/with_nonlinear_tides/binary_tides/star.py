"""Fixed stellar backgrounds and the supplied quadrupole eigenmodes.

``Star.load`` reads the converted PerTDE data. It does not evolve the star.
MESA/GYRE conversion is a separate operation in build_stellar_models.py.

Array conventions
-----------------
omega, n_pg, N, D : (number of radial modes,)
r, rho           : (number of internal radial grid points,)
xi_r, xi_h       : (number of radial modes, number of radial grid points)

The variable r is the internal coordinate x = physical_radius / R_star.
Density is in M_sun/R_sun**3 and omega is in inverse code time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Star:
    """One nonrotating spherical background with real adiabatic modes.

    N is the dimensionless mode norm and D is the signed tidal overlap.
    U = |E_grav| R_star / M_star**2 is a positive binding coefficient.
    gamma is inherited PerTDE metadata and is unused by the binary dynamics.
    """

    name: str
    mass: float
    radius: float
    omega: np.ndarray
    n_pg: np.ndarray
    N: np.ndarray
    D: np.ndarray
    U: float
    gamma: float
    r: np.ndarray
    rho: np.ndarray
    xi_r: np.ndarray
    xi_h: np.ndarray

    @classmethod
    def load(cls, name="MAMS0p15Msun", data_dir=None, modes="all") -> Star:
        """Load a model and select all, f, p, g, or no radial modes.

        The no-mode choice retains mass and radius for point-mass controls.
        Every retained radial mode has all five angular STF components.
        """
        directory = Path(data_dir) if data_dir is not None else DATA_DIRECTORY
        with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}

        orders = data["n_pg"].astype(int)
        if modes == "all":
            selected = np.ones(len(orders), dtype=bool)
        elif modes == "f":
            selected = orders == 0
        elif modes == "p":
            selected = orders > 0
        elif modes == "g":
            selected = orders < 0
        elif modes == "none":
            selected = np.zeros(len(orders), dtype=bool)
        else:
            raise ValueError("modes must be all, f, g, p, or none")

        return cls(
            name=name,
            mass=float(data["mass_msun"]),
            radius=float(data["radius_rsun"]),
            omega=data["omega"][selected],
            n_pg=orders[selected],
            N=data["N"][selected],
            D=data["D"][selected],
            U=float(data["U"]),
            gamma=float(data["gamma"]),
            r=data["r"],
            rho=data["rho"],
            xi_r=data["xi_r"][selected],
            xi_h=data["xi_h"][selected],
        )

    @property
    def coupling(self) -> np.ndarray:
        """Canonical coefficient c_n in Q_n = c_n u_n.

        u_n = sign(D_n) sqrt((8 pi / 15) M R_star**2 N_n) q_n.
        This normalization gives a mode energy (p_n:p_n + omega_n**2 u_n:u_n)/2.
        The eigenfunction sign is recovered when reconstructing displacement.
        """
        return np.sqrt((32 * np.pi / 15) * self.mass * self.radius**2 * self.D**2 / self.N)

    @property
    def lambda_static(self) -> float:
        """Retained-mode response Q = -lambda E at zero forcing frequency."""
        return float(np.sum(self.coupling**2 / (2 * self.omega**2)))

    @property
    def k2(self) -> float:
        """Love number in the convention lambda = (2/3) k2 R_star**5."""
        return 1.5 * self.lambda_static / self.radius**5

    @property
    def binding_energy(self) -> float:
        """Positive gravitational binding-energy magnitude in code units."""
        return self.U * self.mass**2 / self.radius

    def validate(self) -> None:
        """Check the shape and physical domain required by the solver.

        Validation is performed when a BinarySystem is constructed. Repeated
        radial coordinates are permitted because the input can contain interfaces.
        """
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Stellar mass must be finite and positive")
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Stellar radius must be finite and positive")

        mode_count = np.size(self.omega)
        for name in ("omega", "n_pg", "N", "D"):
            if np.shape(getattr(self, name)) != (mode_count,):
                raise ValueError(
                    "Mode frequencies, orders, norms and overlaps must be matching 1D arrays"
                )

        if np.ndim(self.r) != 1 or np.size(self.r) == 0:
            raise ValueError("The internal radial grid must be a nonempty 1D array")
        if np.shape(self.rho) != np.shape(self.r):
            raise ValueError("Density and radial grid must have matching shapes")
        for name in ("xi_r", "xi_h"):
            if np.shape(getattr(self, name)) != (mode_count, np.size(self.r)):
                raise ValueError("Radial profiles and eigenfunctions have inconsistent shapes")

        names = ("omega", "n_pg", "N", "D", "r", "rho", "xi_r", "xi_h")
        arrays = {}
        for name in names:
            value = getattr(self, name)
            if np.iscomplexobj(value):
                raise ValueError("Only real adiabatic stellar data are supported")
            arrays[name] = np.asarray(value, dtype=float)
            if not np.all(np.isfinite(arrays[name])):
                raise ValueError("Stellar profiles must be finite")

        if not np.isfinite(self.U) or self.U <= 0:
            raise ValueError("Binding coefficient must be finite and positive")
        if (
            np.any(arrays["n_pg"] != np.rint(arrays["n_pg"]))
            or len(np.unique(arrays["n_pg"])) != mode_count
        ):
            raise ValueError("Mode orders must be distinct integers")
        if np.any(np.diff(arrays["r"]) < 0) or np.any(arrays["rho"] < 0):
            raise ValueError("Radial grid must be nondecreasing and density nonnegative")
        if np.any(arrays["omega"] <= 0) or np.any(arrays["N"] <= 0):
            raise ValueError("Mode frequencies and norms must be positive")

        for name, value in arrays.items():
            setattr(self, name, value.astype(int) if name == "n_pg" else value)

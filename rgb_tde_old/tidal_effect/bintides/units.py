r"""Code units :math:`G=M_\odot=R_\odot=1`, and every conversion out of them.

Every dynamical quantity in :mod:`bintides` is stored in these units: masses in
:math:`M_\odot`, lengths in :math:`R_\odot`, times in

.. math:: t_0 = \sqrt{\frac{R_\odot^3}{GM_\odot}} \approx 1593\ {\rm s}.

A binary of two stars is not naturally measured in either star's own units, so
the solar scale is the neutral choice (it is what the original binary code
used). Nothing outside this module multiplies by a unit; if a conversion is
missing, add a dimension to :data:`DIMENSIONS` rather than converting inline.

The conversion rule
-------------------
A quantity of dimension :math:`M^aL^bT^c` converts to CGS as

.. math:: X_{\rm cgs} = X_{\rm code}\;M_\odot^{\,a}\,R_\odot^{\,b}\,t_0^{\,c},
   \tag{$\ast$}

and from a star's own units (:math:`G=M_\star=R_\star=1`, the units ``GYRE``
reports frequencies in and :class:`pertde.star.Star` stores data in) to code
units as

.. math:: X_{\rm code} = X_\star\; m^{a}\, r^{b}\,
          \Bigl(\frac{t_\star}{t_0}\Bigr)^{c},
   \qquad \frac{t_\star}{t_0} = \sqrt{\frac{r^3}{m}},
   \tag{$\ast\ast$}

with :math:`m=M_\star/M_\odot` and :math:`r=R_\star/R_\odot`. Both are one line
each (:meth:`CodeUnits.to_cgs`, :meth:`CodeUnits.stellar_to_code`). The
dimension table reuses :class:`pertde.units.Dimension`, so the two packages
cannot disagree about what an energy is.

Why separate constants
----------------------
``pertde`` takes :math:`M_\odot=1.9884\times10^{33}\,{\rm g}` from the MESA
headers; the binary code took the IAU 2015 nominal
:math:`GM_\odot` divided by CODATA 2018 :math:`G`,
:math:`M_\odot=1.988409870698051\times10^{33}\,{\rm g}`. The two differ at
:math:`5\times10^{-6}`, which is invisible in a figure and fatal to a
:math:`10^{-14}` comparison with the original code's star data. So the constants are
an injectable :class:`Constants`, defaulting to the binary code's values; with
them ``MAMS0p15Msun`` masses exactly ``0.14999999999999997`` code units, as it
did before.

Bitwise reproduction of the frequency conversion
------------------------------------------------
For a frequency, :math:`(\ast\ast)` reduces to
:math:`\omega_{\rm code}=\hat\omega\sqrt{m/r^3}`. The factor is evaluated in
exactly that form (not as :math:`(r^3/m)^{-1/2}`), so ``omega`` agrees with the
original converter to the last bit rather than to one ulp. A golden-master mismatch
should mean a physics difference, never a rounding-order one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pertde.units import DAY_S, Dimension

#: Dimensions of every quantity the package converts. ``tidal_field`` is kept as
#: an alias of ``tidal`` because that is pertde's name for the same thing.
DIMENSIONS: dict[str, Dimension] = {
    "dimensionless": Dimension(),
    "mass": Dimension(mass=1),
    "length": Dimension(length=1),
    "time": Dimension(time=1),
    "frequency": Dimension(time=-1),
    "velocity": Dimension(length=1, time=-1),
    "acceleration": Dimension(length=1, time=-2),
    "energy": Dimension(mass=1, length=2, time=-2),
    "power": Dimension(mass=1, length=2, time=-3),
    "specific_energy": Dimension(length=2, time=-2),
    "angular_momentum": Dimension(mass=1, length=2, time=-1),
    "specific_angular_momentum": Dimension(length=2, time=-1),
    "density": Dimension(mass=1, length=-3),
    "quadrupole": Dimension(mass=1, length=2),
    #: K = (8 pi/15) M R^2 N: the mode "mass" multiplying qdot:qdot / 2.
    "stiffness": Dimension(mass=1, length=2),
    #: E_ij ~ GM/R^3 ~ 1/T^2, and its time derivative.
    "tidal": Dimension(time=-2),
    "tidal_field": Dimension(time=-2),
    "tidal_rate": Dimension(time=-3),
    #: Canonical mode coordinate u = sgn(D) sqrt(K) q and coupling c: M^1/2 L.
    "canonical_u": Dimension(mass=0.5, length=1),
    "coupling": Dimension(mass=0.5, length=1),
    #: Canonical momentum p = du/dt.
    "canonical_p": Dimension(mass=0.5, length=1, time=-1),
    #: lambda in Q = -lambda E has dimensions L^5/G = M L^2 T^2.
    "deformability": Dimension(mass=1, length=2, time=2),
    #: beta in Q2 = beta STF(U U): Q ~ beta u^2 with [u]^2 = [Q], so dimensionless.
    "quadratic_quadrupole": Dimension(),
    #: k in V3 = (1/6) k tr(UUU): energy / u^3.
    "cubic_coupling": Dimension(mass=-0.5, length=-1, time=-2),
    #: a, b in V4 = (1/24)[a tr tr + b tr4]: energy / u^4.
    "quartic_coupling": Dimension(mass=-1, length=-2, time=-2),
}

#: CGS -> SI for the base dimensions: grams to kilograms, centimetres to metres.
_KG_PER_G = 1e-3
_M_PER_CM = 1e-2


def _dim(kind: str) -> Dimension:
    try:
        return DIMENSIONS[kind]
    except KeyError:
        raise KeyError(
            f"unknown quantity {kind!r}; known kinds are {sorted(DIMENSIONS)}. "
            "Add it to bintides.units.DIMENSIONS rather than converting inline."
        ) from None


@dataclass(frozen=True)
class Constants:
    r"""The physical constants the code units are built on (CGS).

    Injectable, like :class:`pertde.units.Constants`. The defaults are those of
    the original binary code (CODATA 2018 :math:`G`, IAU 2015 nominal
    :math:`GM_\odot` and :math:`R_\odot`); see the module docstring for why they
    are not pertde's.
    """

    G_cgs: float = 6.67430e-8
    msun_g: float = 1.988409870698051e33
    rsun_cm: float = 6.957e10
    name: str = "IAU-2015-nominal"

    def __post_init__(self) -> None:
        for field_name in ("G_cgs", "msun_g", "rsun_cm"):
            value = getattr(self, field_name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(
                    f"Constants.{field_name} must be finite and positive, got {value!r}")

    def as_dict(self) -> dict:
        """JSON-able record, for run metadata and :meth:`Binary.spec`."""
        return {"G_cgs": self.G_cgs, "msun_g": self.msun_g,
                "rsun_cm": self.rsun_cm, "name": self.name}


#: The binary code's constants; gives t0 = 1592.858465636675 s.
CONSTANTS_DEFAULT = Constants()


@dataclass(frozen=True)
class CodeUnits:
    r"""Units with :math:`G=M_\odot=R_\odot=1`, and every conversion out of them.

    Frozen: a unit system that changes underneath a calculation is a bug you
    will not find.

    Parameters
    ----------
    constants
        The CGS values of :math:`G`, :math:`M_\odot`, :math:`R_\odot`.
    """

    constants: Constants = CONSTANTS_DEFAULT

    # ------------------------------------------------------------------
    # the conversion rule
    # ------------------------------------------------------------------
    def _factor_cgs(self, dim: Dimension) -> float:
        r"""CGS value of one code unit of dimension ``dim``: equation :math:`(\ast)`."""
        c = self.constants
        t0 = np.sqrt(c.rsun_cm**3 / (c.G_cgs * c.msun_g))
        return float(c.msun_g**dim.mass * c.rsun_cm**dim.length * t0**dim.time)

    def factor_cgs(self, kind: str) -> float:
        """CGS value of one code unit of ``kind`` (a key of :data:`DIMENSIONS`)."""
        return self._factor_cgs(_dim(kind))

    def to_cgs(self, x, kind: str):
        """Convert ``x`` from code units to CGS.

        Examples
        --------
        >>> round(float(CodeUnits().to_cgs(1.0, "time")), 6)
        1592.858466
        """
        return np.asarray(x) * self._factor_cgs(_dim(kind))

    def from_cgs(self, x, kind: str):
        """Convert ``x`` from CGS to code units."""
        return np.asarray(x) / self._factor_cgs(_dim(kind))

    def factor_si(self, kind: str) -> float:
        """SI value of one code unit of ``kind``."""
        dim = _dim(kind)
        return self._factor_cgs(dim) * _KG_PER_G**dim.mass * _M_PER_CM**dim.length

    def to_si(self, x, kind: str):
        """Convert ``x`` from code units to SI (kg, m, s)."""
        return np.asarray(x) * self.factor_si(kind)

    def from_si(self, x, kind: str):
        """Convert ``x`` from SI to code units."""
        return np.asarray(x) / self.factor_si(kind)

    # ------------------------------------------------------------------
    # one star's own units (GYRE / pertde.Star) <-> code units
    # ------------------------------------------------------------------
    def star_mass(self, star) -> float:
        r"""Mass of a :class:`pertde.star.Star` in code units, :math:`M_\star/M_\odot`."""
        return float(star.M_star_g / self.constants.msun_g)

    def star_radius(self, star) -> float:
        r"""Radius of a :class:`pertde.star.Star` in code units, :math:`R_\star/R_\odot`."""
        return float(star.R_star_cm / self.constants.rsun_cm)

    def _factor_stellar(self, dim: Dimension, star) -> float:
        r"""Code value of one stellar unit of ``dim``: equation :math:`(\ast\ast)`.

        Written with :math:`\sqrt{m/r^3}` raised to :math:`-c`, so that a
        frequency picks up exactly :math:`\sqrt{m/r^3}` (see the module
        docstring on bitwise reproduction).
        """
        m, r = self.star_mass(star), self.star_radius(star)
        return float(m**dim.mass * r**dim.length * np.sqrt(m / r**3) ** (-dim.time))

    def stellar_to_code(self, x, kind: str, star):
        r"""Convert ``x`` from ``star``'s units (:math:`G=M_\star=R_\star=1`) to code units."""
        return np.asarray(x) * self._factor_stellar(_dim(kind), star)

    def code_to_stellar(self, x, kind: str, star):
        r"""Convert ``x`` from code units to ``star``'s units (:math:`G=M_\star=R_\star=1`).

        The bridge to :mod:`pertde`: from stellar units,
        :meth:`pertde.units.UnitSystem.stellar_to_bh` reaches black hole units.
        """
        return np.asarray(x) / self._factor_stellar(_dim(kind), star)

    def gyre_omega_to_code(self, star, omega_gyre) -> np.ndarray:
        r"""Convert ``GYRE`` eigenfrequencies to code units.

        ``GYRE`` reports :math:`\hat\omega` in :math:`\sqrt{GM_\star/R_\star^3}`,
        so

        .. math:: \omega_{\rm code} = \hat\omega\,
                  \sqrt{\frac{M_\star/M_\odot}{(R_\star/R_\odot)^3}} .
        """
        return self.stellar_to_code(omega_gyre, "frequency", star)

    # ------------------------------------------------------------------
    # named scales (all through the rule above)
    # ------------------------------------------------------------------
    @property
    def mass_g(self) -> float:
        return self.factor_cgs("mass")

    @property
    def time_s(self) -> float:
        r""":math:`t_0=\sqrt{R_\odot^3/GM_\odot}`, about 1593 s."""
        return self.factor_cgs("time")

    @property
    def velocity_cm_s(self) -> float:
        return self.factor_cgs("velocity")

    @property
    def energy_erg(self) -> float:
        r""":math:`GM_\odot^2/R_\odot` in erg."""
        return self.factor_cgs("energy")

    @property
    def angular_momentum_cgs(self) -> float:
        return self.factor_cgs("angular_momentum")

    @property
    def velocity_m_s(self) -> float:
        return self.factor_si("velocity")

    @property
    def energy_J(self) -> float:
        r""":math:`GM_\odot^2/R_\odot` in joule, about :math:`3.79\times10^{41}`."""
        return self.factor_si("energy")

    @property
    def angular_momentum_si(self) -> float:
        return self.factor_si("angular_momentum")

    # ------------------------------------------------------------------
    # conveniences used by scripts and figures
    # ------------------------------------------------------------------
    def to_hours(self, t):
        """Convert a code time to hours."""
        return self.to_cgs(t, "time") / 3600.0

    def to_days(self, t):
        """Convert a code time to days."""
        return self.to_cgs(t, "time") / DAY_S

    def from_hours(self, hours):
        """Convert hours to code time."""
        return self.from_cgs(np.asarray(hours) * 3600.0, "time")

    def velocity_to_kms(self, v):
        """Convert a code velocity to km/s."""
        return self.to_cgs(v, "velocity") / 1e5

    def velocity_from_kms(self, v_kms):
        """Convert km/s to code velocity."""
        return self.from_cgs(np.asarray(v_kms) * 1e5, "velocity")

    def summary(self) -> str:
        """A short report of the scales; print it at the top of a run."""
        c = self.constants
        return "\n".join([
            f"code units    : G = M_sun = R_sun = 1  [{c.name}]",
            f"G             : {c.G_cgs:.6e} cm^3 g^-1 s^-2",
            f"M_sun         : {c.msun_g:.15e} g",
            f"R_sun         : {c.rsun_cm:.6e} cm",
            f"t0            : {self.time_s:.12f} s",
            f"velocity      : {self.velocity_m_s / 1e3:.6f} km/s",
            f"energy        : {self.energy_J:.12e} J",
            f"ang. momentum : {self.angular_momentum_si:.6e} kg m^2/s",
        ])

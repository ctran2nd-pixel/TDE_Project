r"""Unit systems and the conversions between them.

This module exists because the single most expensive class of bug in this
subject is a wrong power of :math:`R_\star`, and the published code converts
inline, in several places, with no test. Here every conversion goes through one
function, derived from dimensional analysis, and that function is tested against
the cases we already know by hand.

The three unit systems
----------------------

**Physical (CGS).** What ``MESA`` and ``GYRE`` emit. Used only at the boundary.

**Black hole units.** :math:`G = c = M_{\rm BH} = 1`. Lengths and times are
measured in :math:`GM_{\rm BH}/c^2` and :math:`GM_{\rm BH}/c^3`. This is the
package's **internal** system: it is what the relativistic literature uses, and
it is what makes ``Rp=6.2`` and ``a=0.99`` mean what a reader expects.

**Stellar units.** :math:`G = M_\star = R_\star = 1`, so times are in
:math:`t_\star=\sqrt{R_\star^3/GM_\star}`. Natural for the stellar side: ``GYRE``
reports eigenfrequencies directly in :math:`\sqrt{GM_\star/R_\star^3}`, and the
quadrupole Green's function has no stray prefactors. Available through the
converters below, never used internally.

The conversion rule
-------------------

Work in geometric units, where :math:`G=c=1` and every quantity is a power of
length. A quantity :math:`X` with dimensions :math:`M^a L^b T^c` then has
geometric dimension :math:`L^{a+b+c}`, and

.. math::
   X_{\rm BH} = \frac{X_{\rm geom}}{\ell_{\rm BH}^{\,a+b+c}},
   \qquad
   X_{\star} = \frac{X_{\rm geom}}
                    {\ell_\star^{\,a}\,R_\star^{\,b}\,(c\,t_\star)^{\,c}},

with :math:`\ell_{\rm BH}=GM_{\rm BH}/c^2` and :math:`\ell_\star=GM_\star/c^2`
the gravitational radii of the two masses. Eliminating :math:`X_{\rm geom}`,

.. math::
   \frac{X_\star}{X_{\rm BH}}
   = \frac{\ell_{\rm BH}^{\,a+b+c}}
          {\ell_\star^{\,a}\,R_\star^{\,b}\,(c\,t_\star)^{\,c}} .
   \tag{$\ast$}

:func:`UnitSystem.bh_to_stellar` is one line implementing :math:`(\ast)`. Two
sanity checks that it reproduces, and that are asserted in the test suite:

* energy, :math:`(a,b,c)=(1,2,-2)`, gives
  :math:`X_\star = X_{\rm BH}\,\hat R_\star/q^2`;
* time, :math:`(a,b,c)=(0,0,1)`, gives
  :math:`X_\star = X_{\rm BH}\sqrt{q/\hat R_\star^3}`,

where :math:`\hat R_\star = R_\star/\ell_{\rm BH}` and :math:`q=M_\star/M_{\rm BH}`.
Both were derived by hand from the published code and are exactly the two
conversions it performs inline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# ----------------------------------------------------------------------
# physical constants (CGS unless stated)
# ----------------------------------------------------------------------

#: Solar mass in grams, matching the value in ``MESA``/``GYRE`` output headers.
MSUN_G = 1.9884e33

#: Newton's constant, :math:`{\rm cm^3\,g^{-1}\,s^{-2}}`.
G_CGS = 6.67430e-8

#: Speed of light, :math:`{\rm cm\,s^{-1}}`.
C_CGS = 2.99792458e10

#: Seconds in a day and in a Julian year.
DAY_S = 86400.0
YEAR_S = 365.25 * DAY_S


@dataclass(frozen=True)
class Constants:
    r"""The physical constants a run is built on.

    Injectable, and therefore testable, for one concrete reason. The published
    code hard-codes two solar-mass conventions that disagree with each other: it
    takes :math:`M_\odot = 1.9884\times10^{33}\,\mathrm{g}` for the stellar mass
    but :math:`GM_\odot/c^2 = 1476.55\,\mathrm{m}` for the length conversion,
    whereas its own :math:`M_\odot` implies :math:`1476.62\,\mathrm{m}`. The
    resulting :math:`4.6\times10^{-5}` inconsistency propagates into every length,
    including :math:`R_p`.

    That is far too small to see in a figure and far too large to let two codes
    agree at :math:`10^{-13}`. So rather than silently picking one, we make the
    choice explicit: :data:`CONSTANTS_SELF_CONSISTENT` is the default,
    :data:`CONSTANTS_PERTDE_LEGACY` reproduces the published numbers exactly.
    """

    msun_g: float = MSUN_G
    G_cgs: float = G_CGS
    c_cgs: float = C_CGS
    #: :math:`GM_\odot/c^2` in centimetres. ``None`` derives it from the three
    #: constants above, which is the self-consistent choice.
    gm_sun_over_c2_cm: float | None = None
    name: str = "self-consistent"

    @property
    def l_sun_cm(self) -> float:
        r""":math:`GM_\odot/c^2` in centimetres."""
        if self.gm_sun_over_c2_cm is not None:
            return self.gm_sun_over_c2_cm
        return self.G_cgs * self.msun_g / self.c_cgs**2


#: Default: every constant derived from the same three inputs.
CONSTANTS_SELF_CONSISTENT = Constants()

#: Reproduces ``PerTDE`` bit-for-bit, including its internal inconsistency.
#: Used by the golden-master tests; avoid it for new work.
CONSTANTS_PERTDE_LEGACY = Constants(
    gm_sun_over_c2_cm=1476.55 * 100.0, name="pertde-legacy"
)

#: :math:`GM_\odot/c^2` in centimetres, self-consistent value.
GM_SUN_OVER_C2_CM = CONSTANTS_SELF_CONSISTENT.l_sun_cm


class Dimension(NamedTuple):
    r"""Exponents :math:`(a,b,c)` of :math:`M^a L^b T^c`."""

    mass: float = 0.0
    length: float = 0.0
    time: float = 0.0

    @property
    def geometric(self) -> float:
        r"""The exponent :math:`a+b+c` of length in :math:`G=c=1` units."""
        return self.mass + self.length + self.time


#: Dimensions of every quantity the package converts. Referring to these by name
#: rather than passing exponents inline is what makes a conversion reviewable.
DIMENSIONS: dict[str, Dimension] = {
    "dimensionless": Dimension(),
    "mass": Dimension(mass=1),
    "length": Dimension(length=1),
    "time": Dimension(time=1),
    "frequency": Dimension(time=-1),
    "velocity": Dimension(length=1, time=-1),
    "energy": Dimension(mass=1, length=2, time=-2),
    "specific_energy": Dimension(length=2, time=-2),
    "angular_momentum": Dimension(mass=1, length=2, time=-1),
    "specific_angular_momentum": Dimension(length=2, time=-1),
    "density": Dimension(mass=1, length=-3),
    "tidal_field": Dimension(time=-2),           # E_ij ~ GM/R^3 ~ 1/T^2
    "quadrupole": Dimension(mass=1, length=2),
    #: The retarded Green's function of the quadrupole response, M L^2 T.
    "greens_function": Dimension(mass=1, length=2, time=1),
}


@dataclass(frozen=True)
class UnitSystem:
    r"""The three dimensionful facts of a run, and every conversion between them.

    Parameters
    ----------
    MBH_msun
        Black hole mass in solar masses.
    M_star_g, R_star_cm
        Stellar mass in grams and radius in centimetres, as reported by ``GYRE``.

    Notes
    -----
    Frozen (immutable) on purpose: a unit system that changes underneath a
    calculation is a bug you will not find. Build a new one instead.
    """

    MBH_msun: float
    M_star_g: float
    R_star_cm: float
    constants: Constants = CONSTANTS_SELF_CONSISTENT

    # ------------------------------------------------------------------
    # the three fundamental scales
    # ------------------------------------------------------------------
    @property
    def l_bh_cm(self) -> float:
        r""":math:`\ell_{\rm BH} = GM_{\rm BH}/c^2` in centimetres."""
        return self.constants.l_sun_cm * self.MBH_msun

    @property
    def l_star_cm(self) -> float:
        r""":math:`\ell_\star = GM_\star/c^2` in centimetres.

        Written as :math:`(M_\star/M_\odot)\,\ell_\odot` rather than
        :math:`GM_\star/c^2`, so that it uses the *same* solar reference as
        :attr:`l_bh_cm`. That guarantees the identity

        .. math:: \ell_\star = q\,\ell_{\rm BH}

        exactly, for any constants set. It matters: the frequency conversion
        reduces to :math:`\sqrt{q/\hat R_\star^3}` only when that identity holds,
        and with the legacy constants -- where :math:`\ell_\odot` is tabulated
        rather than derived -- computing this from :math:`G` instead would break
        it at :math:`2\times10^{-5}`. That is exactly the size of discrepancy
        that makes a golden-master comparison fail for reasons that have nothing
        to do with the physics.
        """
        return (self.M_star_g / self.constants.msun_g) * self.constants.l_sun_cm

    @property
    def t_star_s(self) -> float:
        r"""Stellar dynamical time :math:`t_\star=\sqrt{R_\star^3/GM_\star}` in seconds.

        Expressed as :math:`\sqrt{R_\star^3/\ell_\star}/c`, which is the same
        thing whenever :math:`\ell_\star=GM_\star/c^2` and keeps the whole system
        consistent when :math:`\ell_\odot` comes from a table instead.

        About 1600 s for the Sun. Fallback times come out in years, and the ratio
        of the two is why a tidal disruption is a slow flare produced by a fast
        event.
        """
        return float(np.sqrt(self.R_star_cm**3 / self.l_star_cm) / self.constants.c_cgs)

    @property
    def t_bh_s(self) -> float:
        r""":math:`GM_{\rm BH}/c^3` in seconds."""
        return self.l_bh_cm / self.constants.c_cgs

    # ------------------------------------------------------------------
    # the dimensionless numbers the physics actually depends on
    # ------------------------------------------------------------------
    @property
    def mass_ratio(self) -> float:
        r""":math:`q = M_\star/M_{\rm BH}`."""
        return self.M_star_g / (self.MBH_msun * self.constants.msun_g)

    @property
    def R_star_bh(self) -> float:
        r"""Stellar radius in black hole units, :math:`\hat R_\star=R_\star/\ell_{\rm BH}`."""
        return self.R_star_cm / self.l_bh_cm

    @property
    def M_star_msun(self) -> float:
        """Stellar mass in solar masses."""
        return self.M_star_g / MSUN_G

    @property
    def tidal_radius_bh(self) -> float:
        r""":math:`r_t = R_\star (M_{\rm BH}/M_\star)^{1/3}`, in black hole units."""
        return self.R_star_bh * self.mass_ratio ** (-1.0 / 3.0)

    # ------------------------------------------------------------------
    # the conversion rule
    # ------------------------------------------------------------------
    def _factor(self, dim: Dimension) -> float:
        r"""Return :math:`X_\star/X_{\rm BH}` for a quantity of dimension ``dim``.

        This is equation :math:`(\ast)` of the module docstring, with all three
        scales expressed in centimetres so the ratio is dimensionless.
        """
        num = self.l_bh_cm**dim.geometric
        den = (
            self.l_star_cm**dim.mass
            * self.R_star_cm**dim.length
            * (C_CGS * self.t_star_s) ** dim.time
        )
        return num / den

    def bh_to_stellar(self, x, kind: str):
        """Convert ``x`` from black hole units to stellar units.

        Parameters
        ----------
        x
            Scalar or array in black hole units.
        kind
            A key of :data:`DIMENSIONS`, e.g. ``"energy"`` or ``"time"``.

        Examples
        --------
        >>> u = UnitSystem(1e6, 1.9884e33, 7.206e10)
        >>> round(u.bh_to_stellar(1.0, "time") / np.sqrt(
        ...     u.mass_ratio / u.R_star_bh**3), 12)
        1.0
        """
        return np.asarray(x) * self._factor(_dim(kind))

    def stellar_to_bh(self, x, kind: str):
        """Convert ``x`` from stellar units to black hole units."""
        return np.asarray(x) / self._factor(_dim(kind))

    def bh_to_cgs(self, x, kind: str):
        r"""Convert ``x`` from black hole units to CGS.

        Uses :math:`X_{\rm phys} = X_{\rm BH}\,\ell_{\rm BH}^{a+b+c}` in geometric
        units, then restores factors of :math:`G` and :math:`c` so the answer is
        in grams, centimetres and seconds.
        """
        dim = _dim(kind)
        x_geom = np.asarray(x) * self.l_bh_cm**dim.geometric      # cm^(a+b+c)
        # geometric -> CGS: each mass costs c^2/G, each time costs 1/c
        return x_geom * (C_CGS**2 / G_CGS) ** dim.mass * (1.0 / C_CGS) ** dim.time

    # ------------------------------------------------------------------
    # convenience wrappers for the conversions used constantly
    # ------------------------------------------------------------------
    def time_bh_to_days(self, t_bh):
        """Convert a time in :math:`GM_{\\rm BH}/c^3` to days."""
        return np.asarray(t_bh) * self.t_bh_s / DAY_S

    def time_bh_to_years(self, t_bh):
        """Convert a time in :math:`GM_{\\rm BH}/c^3` to years."""
        return np.asarray(t_bh) * self.t_bh_s / YEAR_S

    def length_star_to_bh(self, x_star):
        r"""Convert a length from :math:`R_\star` to :math:`GM_{\rm BH}/c^2`.

        This is the conversion a user needs when they think in stellar radii but
        the API takes ``Rp`` in black hole units.
        """
        return np.asarray(x_star) * self.R_star_bh

    def length_bh_to_star(self, x_bh):
        r"""Convert a length from :math:`GM_{\rm BH}/c^2` to :math:`R_\star`."""
        return np.asarray(x_bh) / self.R_star_bh

    def gyre_omega_to_bh(self, omega_gyre):
        r"""Convert ``GYRE`` eigenfrequencies to black hole units.

        ``GYRE`` reports :math:`\omega` in units of :math:`\sqrt{GM_\star/R_\star^3}`,
        i.e. already in stellar units, so this is
        :meth:`stellar_to_bh` with ``kind="frequency"``:

        .. math:: \omega_{\rm BH}
                  = \omega_{\rm GYRE}\,\sqrt{q/\hat R_\star^3}.
        """
        return self.stellar_to_bh(omega_gyre, "frequency")

    def summary(self) -> str:
        """A short report; print it at the top of any run."""
        return "\n".join([
            f"M_BH          : {self.MBH_msun:.4e} Msun",
            f"M_star        : {self.M_star_msun:.4f} Msun",
            f"R_star        : {self.R_star_cm:.4e} cm = {self.R_star_bh:.6f} GM_BH/c^2",
            f"q = M*/M_BH   : {self.mass_ratio:.4e}",
            f"r_tidal       : {self.tidal_radius_bh:.4f} GM_BH/c^2",
            f"t_star        : {self.t_star_s:.2f} s",
            f"GM_BH/c^3     : {self.t_bh_s:.4f} s",
        ])

    # ------------------------------------------------------------------
    @classmethod
    def from_star(cls, star, MBH_msun: float) -> "UnitSystem":
        """Build from a :class:`pertde.star.Star` and a black hole mass."""
        return cls(MBH_msun=MBH_msun,
                   M_star_g=star.M_star_g,
                   R_star_cm=star.R_star_cm)


def _dim(kind: str) -> Dimension:
    try:
        return DIMENSIONS[kind]
    except KeyError:
        raise KeyError(
            f"unknown quantity {kind!r}; known kinds are "
            f"{sorted(DIMENSIONS)}. Add it to DIMENSIONS rather than "
            "converting inline."
        ) from None

"""The coupled orbital and tidal equations.

Read this module after the short bound-binary example. The physical core is
tidal_components(), quadrupoles(), acceleration(), and rhs(). Data loading,
initial conditions, diagnostics, and integration live in their own modules.

State convention
----------------
y = (R[3], V[3], u[number of radial modes, 5], p[number of radial modes, 5]).
R = z1 - z2 is the relative position and V is the relative velocity.
u and p are canonical mode coordinates and momenta, with p = du/dt.
All arrays are flattened only at the ODE boundary.

Hamiltonian in code units
------------------------
H = mu V**2/2 - M1 M2/r
    + sum_n (p_n:p_n + omega_n**2 u_n:u_n)/2
    + sum_A (V3_A + V4_A) + sum_A Q_phys,A:E_A/2.

The optional cubic/quartic potential and quadratic physical quadrupole are
defined in nonlinear.py. Setting nonlinear=None retains the linear model.

Both mode forcing and orbital backreaction follow from this same Hamiltonian.
"""

from __future__ import annotations

import numpy as np

from .star import Star
from .tensors import BASIS
from . import initial_conditions
from .diagnostics import compute_diagnostics
from .integrate import integrate


class BinarySystem:
    """Two fixed stellar backgrounds with conservative dynamical tides.

    The star labels stored in owner are 0 and 1. Modes of star 0 precede
    modes of star 1. Within each star, the input radial-mode order is kept.
    The physical coefficients c and omega use the notation of THEORY.md.
    """

    def __init__(self, star1: Star, star2: Star, nonlinear=None):
        star1.validate()
        star2.validate()
        self.stars = (star1, star2)
        # Coefficients are in the same canonical u coordinates as the kinetic
        # energy. None preserves the original linear implementation exactly.
        self.nonlinear = nonlinear
        if nonlinear is not None:
            if len(nonlinear) != 2:
                raise ValueError("Supply one NonlinearCouplings object per star")
            for star, coefficients in zip(self.stars, nonlinear):
                coefficients.validate_for_star(star)

        self.mass = np.array([star1.mass, star2.mass])
        self.total_mass = self.mass.sum()
        self.mu = np.prod(self.mass) / self.total_mass
        self.contact_radius = star1.radius + star2.radius

        counts = [len(star.omega) for star in self.stars]
        self.n_modes = sum(counts)
        self.owner = np.repeat([0, 1], counts)
        self.omega = np.concatenate([star.omega for star in self.stars])
        self.c = np.concatenate([star.coupling for star in self.stars])
        self.companion_mass = self.mass[1 - self.owner]

        self.n_coords = 5 * self.n_modes
        self.size = 6 + 2 * self.n_coords
        self.u_slice = slice(6, 6 + self.n_coords)
        self.p_slice = slice(6 + self.n_coords, self.size)

    def unpack(self, state):
        """Return R[3], V[3], u[n_modes,5], and p[n_modes,5] for one time."""
        position = state[:3]
        velocity = state[3:6]
        u = state[self.u_slice].reshape(self.n_modes, 5)
        p = state[self.p_slice].reshape(self.n_modes, 5)
        return position, velocity, u, p

    def tidal_components(self, position):
        """Return E_A,a with shape (2,5).

        E_A,ij = M_B (delta_ij - 3 n_i n_j) / r**3.
        Projection onto the STF basis removes the delta_ij term.
        """
        separation = np.linalg.norm(position)
        direction = position / separation

        # n_i B_a,ij n_j leaves the STF component index a unsummed.
        unit_mass_field = (
            -3 * np.einsum("i,aij,j->a", direction, BASIS, direction) / separation**3
        )
        return self.mass[::-1, None] * unit_mass_field

    def quadrupoles(self, u):
        """Return physical Q_A with shape (2,3,3), including optional Q2."""
        components = np.zeros((2, 5))
        np.add.at(components, self.owner, self.c[:, None] * u)
        result = np.einsum("Aa,aij->Aij", components, BASIS)
        if self.nonlinear is not None:
            for index, coefficients in enumerate(self.nonlinear):
                result[index] += coefficients.quadrupole(u[self.owner == index])
        return result

    def intrinsic_nonlinear_energy(self, u):
        """Cubic plus quartic internal potential by star, in code energy units."""
        if self.nonlinear is None:
            return np.zeros(2)
        return np.array([
            coefficients.intrinsic_energy(u[self.owner == index])
            for index, coefficients in enumerate(self.nonlinear)
        ])

    def potential(self, position, u):
        """Common orbital, harmonic, cubic, quartic, and tidal potential.

        V = -M1 M2/r + sum omega² u²/2 + V3 + V4 + sum E:Q_phys/2.
        The retained interstellar multipole order is monopole--quadrupole.
        """
        fields = self.tidal_components(position)
        quadrupoles = self.quadrupoles(u)
        components = np.einsum("Aij,aij->Aa", quadrupoles, BASIS)
        return float(
            -np.prod(self.mass) / np.linalg.norm(position)
            + 0.5 * np.sum(self.omega[:, None] ** 2 * u * u)
            + self.intrinsic_nonlinear_energy(u).sum()
            + 0.5 * np.sum(fields * components)
        )

    def mode_acceleration(self, position, u):
        """Return -dV/du, including intrinsic and external nonlinear terms."""
        fields = self.tidal_components(position)
        result = -self.omega[:, None] ** 2 * u - 0.5 * self.c[:, None] * fields[self.owner]
        if self.nonlinear is not None:
            for index, coefficients in enumerate(self.nonlinear):
                selected = self.owner == index
                result[selected] -= coefficients.intrinsic_gradient(u[selected])
                result[selected] -= coefficients.tidal_gradient(u[selected], fields[index])
        return result

    def mode_stiffness(self, position, u):
        """Symmetric Hessian d²V/du² used by equilibrium initialization."""
        hessian = np.diag(np.repeat(self.omega ** 2, 5))
        if self.nonlinear is not None:
            triple = np.einsum("aij,bjk,cki->abc", BASIS, BASIS, BASIS)
            fields = self.tidal_components(position)
            for index, coefficients in enumerate(self.nonlinear):
                selected = self.owner == index
                coords = np.flatnonzero(np.repeat(selected, 5))
                tidal = np.einsum("nm,c,abc->namb", coefficients.beta, fields[index], triple)
                block = coefficients.intrinsic_hessian(u[selected])
                block += tidal.reshape(len(coords), len(coords))
                hessian[np.ix_(coords, coords)] += block
        return hessian

    def acceleration(self, position, u):
        """Relative acceleration, including the instantaneous mode backreaction.

        a_tide = 3/(mu r**4) sum_A M_B [Q_A n - (5/2) Q_A,nn n].
        The derivative of H_int is taken at fixed mode amplitudes u.
        """
        separation = np.linalg.norm(position)
        direction = position / separation

        # These are the five components of sum_A M_B Q_A.
        weighted_quadrupole = np.sum((self.c * self.companion_mass)[:, None] * u, axis=0)
        if self.nonlinear is not None:
            # Differentiate at fixed canonical modes. The same physical Q
            # appears here, in the source force, and in the energy.
            weighted_quadrupole = np.einsum(
                "A,Aij,aij->a", self.mass[::-1], self.quadrupoles(u), BASIS
            )
        quadrupole_times_direction = np.einsum(
            "a,aij,j->i", weighted_quadrupole, BASIS, direction
        )
        radial_contraction = np.dot(direction, quadrupole_times_direction)

        point_mass_acceleration = -self.total_mass * direction / separation**2
        tidal_acceleration = (
            3
            / (self.mu * separation**4)
            * (quadrupole_times_direction - 2.5 * radial_contraction * direction)
        )
        return point_mass_acceleration + tidal_acceleration

    def rhs(self, time, state):
        """Evaluate d(R,V,u,p)/dt for the ODE integrator.

        Rdot = V
        Vdot = a_point_mass + a_tide
        udot = p
        pdot = -omega**2 u - c E/2 - d(V3+V4)/du - d(E:Q2/2)/du

        time is required by the integrator interface. The equations themselves
        are autonomous. Both stars' fields and mode forces use this same state.
        """
        position, velocity, u, p = self.unpack(state)
        p_dot = self.mode_acceleration(position, u)

        return np.concatenate(
            (
                velocity,
                self.acceleration(position, u),
                p.ravel(),
                p_dot.ravel(),
            )
        )

    # The following methods are the public entry points to separate modules.
    # Keeping them here also preserves the original user-facing API.

    def initial_state(self, R, V, mode_initialization="zero"):
        """See initial_conditions.from_position_velocity()."""
        return initial_conditions.from_position_velocity(self, R, V, mode_initialization)

    def eccentric_initial_state(
        self, semimajor_axis, eccentricity, mode_initialization="adiabatic"
    ):
        """See initial_conditions.eccentric_orbit()."""
        return initial_conditions.eccentric_orbit(
            self, semimajor_axis, eccentricity, mode_initialization
        )

    def encounter_initial_state(self, pericenter, v_infinity, start_radius):
        """See initial_conditions.incoming_encounter()."""
        return initial_conditions.incoming_encounter(self, pericenter, v_infinity, start_radius)

    def circular_initial_state(self, separation):
        """See initial_conditions.periodic_circular_orbit()."""
        return initial_conditions.periodic_circular_orbit(self, separation)

    def diagnostics(self, t, y):
        """Compute observables on an already sampled trajectory."""
        return compute_diagnostics(self, t, y)

    def run(
        self,
        y0,
        t_end,
        samples=2001,
        rtol=1e-10,
        atol=1e-12,
        max_step=np.inf,
        outbound_radius=None,
        label="simulation",
    ):
        """Integrate this system. See integrate.py for events and error reporting."""
        return integrate(
            self,
            y0,
            t_end,
            samples=samples,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            outbound_radius=outbound_radius,
            label=label,
        )

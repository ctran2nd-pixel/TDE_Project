"""Initial states for a general orbit, an ellipse, and an incoming encounter.

All orbital lengths and velocities are in code units. The eccentric orbit
starts at apocenter. The encounter starts at a finite incoming separation.
The periodic circular constructor additionally solves tidal force balance.
"""

import numpy as np
from scipy.optimize import root_scalar, root

from .tensors import BASIS


def from_position_velocity(system, position, velocity, mode_initialization="zero"):
    """Prepare y = (R,V,u,p) from two Cartesian vectors.

    zero      sets u = p = 0 at the initial time.
    adiabatic follows the stable instantaneous equilibrium and its time
              derivative. In the linear limit this gives
              u = -c E/(2 omega**2), p = -c Edot/(2 omega**2).

    These choices affect only initialization. Evolution always uses rhs().
    """
    if np.shape(position) != (3,) or np.shape(velocity) != (3,):
        raise ValueError("Position and velocity must each have three components")

    state = np.zeros(system.size)
    state[:3] = position
    state[3:6] = velocity
    if not np.all(np.isfinite(state[:6])):
        raise ValueError("Initial position and velocity must be finite")
    if np.linalg.norm(state[:3]) <= system.contact_radius:
        raise ValueError("Initial stellar surfaces overlap or touch")

    if mode_initialization == "zero":
        return state
    if mode_initialization != "adiabatic":
        raise ValueError("mode_initialization must be zero or adiabatic")

    fields = system.tidal_components(state[:3])
    u = -0.5 * system.c[:, None] * fields[system.owner] / system.omega[:, None] ** 2

    position, velocity = state[:3], state[3:6]
    separation = np.linalg.norm(position)
    direction = position / separation
    radial_speed = np.dot(direction, velocity)
    direction_rate = (velocity - radial_speed * direction) / separation

    # Differentiate -3 n_i B_a,ij n_j / r**3 before inserting companion mass.
    unit_field_rate = 9 * radial_speed / separation**4 * np.einsum(
        "i,aij,j->a", direction, BASIS, direction
    ) - 6 / separation**3 * np.einsum("i,aij,j->a", direction_rate, BASIS, direction)
    p = (
        -0.5
        * system.c[:, None]
        * system.companion_mass[:, None]
        * unit_field_rate
        / system.omega[:, None] ** 2
    )
    if system.nonlinear is not None and system.n_modes:
        # Start from the weak-field linear equilibrium. The full cubic and
        # quartic Hessian must remain positive for adiabatic preparation.
        solution = root(
            lambda flat: -system.mode_acceleration(position, flat.reshape(u.shape)).ravel(),
            u.ravel(),
            jac=lambda flat: system.mode_stiffness(position, flat.reshape(u.shape)),
            tol=1e-11,
        )
        u = solution.x.reshape(u.shape)
        scale = max(float(np.max(np.abs(system.omega[:, None] ** 2 * u))), 1e-30)
        if np.max(np.abs(system.mode_acceleration(position, u))) > 1e-9 * scale:
            raise ValueError("Nonlinear adiabatic equilibrium did not converge")
        stiffness = system.mode_stiffness(position, u)
        if np.linalg.eigvalsh(stiffness)[0] <= 0:
            raise ValueError("Nonlinear adiabatic equilibrium is not a stable weak-tide branch")
        field_rate = system.mass[::-1, None] * unit_field_rate
        forcing_rate = -0.5 * system.c[:, None] * field_rate[system.owner]
        for index, coefficients in enumerate(system.nonlinear):
            selected = system.owner == index
            forcing_rate[selected] -= coefficients.tidal_gradient(u[selected], field_rate[index])
        p = np.linalg.solve(stiffness, forcing_rate.ravel()).reshape(u.shape)
    state[system.u_slice] = u.ravel()
    state[system.p_slice] = p.ravel()
    return state


def eccentric_orbit(system, semimajor_axis, eccentricity, mode_initialization="adiabatic"):
    """Start a planar osculating Kepler ellipse at apocenter.

    r_apocenter = a (1 + e)
    v_apocenter**2 = M_total (1 - e) / r_apocenter

    Setting e = 0 here uses the selected instantaneous mode preparation.
    periodic_circular_orbit() prepares the periodic driven mode pattern.
    """
    if (
        not np.isfinite(semimajor_axis)
        or not np.isfinite(eccentricity)
        or semimajor_axis <= 0
        or not 0 <= eccentricity < 1
    ):
        raise ValueError("Require a>0 and 0<=e<1")

    apocenter = semimajor_axis * (1 + eccentricity)
    speed = np.sqrt(system.total_mass * (1 - eccentricity) / apocenter)
    return from_position_velocity(system, [apocenter, 0, 0], [0, speed, 0], mode_initialization)


def incoming_encounter(system, pericenter, v_infinity, start_radius):
    """Start an incoming Kepler hyperbola with zero modes at finite radius.

    pericenter labels the initial point-mass orbit. Actual closest approach
    is measured from the coupled trajectory. v_infinity = 0 is permitted.
    """
    if (
        not np.all(np.isfinite([pericenter, v_infinity, start_radius]))
        or v_infinity < 0
        or pericenter <= system.contact_radius
        or start_radius <= pericenter
    ):
        raise ValueError("Require vinf>=0, rp>surface contact, and R0>rp")

    # Energy at pericenter fixes the specific orbital angular momentum h.
    h = np.sqrt(pericenter**2 * v_infinity**2 + 2 * system.total_mass * pericenter)
    tangential_speed = h / start_radius
    radial_speed_squared = (
        v_infinity**2 + 2 * system.total_mass / start_radius - tangential_speed**2
    )
    if radial_speed_squared < 0:
        raise ValueError("Invalid hyperbolic initial state")

    position = [start_radius, 0, 0]
    velocity = [-np.sqrt(radial_speed_squared), tangential_speed, 0]
    return from_position_velocity(system, position, velocity)


def _driven_circular_state(system, separation, orbital_frequency):
    """Periodic mode solution at phase R = (r,0,0) for a trial Omega.

    The a=0 component is constant. Components a=1,2 rotate at 2*Omega,
    producing the oscillator denominator omega_n**2 - 4*Omega**2.
    """
    state = from_position_velocity(
        system, [separation, 0, 0], [0, orbital_frequency * separation, 0]
    )
    if system.n_modes == 0:
        return state

    active = system.c > 0
    field_amplitude = system.companion_mass / separation**3
    u = np.zeros((system.n_modes, 5))
    p = np.zeros_like(u)
    u[:, 0] = -system.c * np.sqrt(1.5) * field_amplitude / (2 * system.omega**2)
    u[active, 1] = (
        3
        * system.c[active]
        * field_amplitude[active]
        / (2 * np.sqrt(2) * (system.omega[active] ** 2 - 4 * orbital_frequency**2))
    )
    p[:, 2] = 2 * orbital_frequency * u[:, 1]
    state[system.u_slice] = u.ravel()
    state[system.p_slice] = p.ravel()
    return state


def periodic_circular_orbit(system, separation):
    """Return (state, Omega) for the selected weak-tide circular branch.

    The root satisfies Omega**2 + acceleration_x/r = 0, using the driven
    modes at that same Omega. The search runs from Omega_K to at most
    1.1*Omega_K and stays below the first coupled resonance. Failure here
    concerns that selected search interval, not all possible circular states.
    """
    if not np.isfinite(separation) or separation <= system.contact_radius:
        raise ValueError("Circular orbit must be outside contact")
    if system.nonlinear is not None and system.n_modes:
        return _nonlinear_circular_orbit(system, separation)

    kepler_frequency = np.sqrt(system.total_mass / separation**3)
    active = system.c > 0
    if np.any(active) and 2 * kepler_frequency >= np.min(system.omega[active]):
        raise ValueError("Requested circular branch crosses a mode resonance")

    def state_at(frequency):
        return _driven_circular_state(system, separation, frequency)

    def force_balance(frequency):
        position, _, u, _ = system.unpack(state_at(frequency))
        acceleration_x = system.acceleration(position, u)[0]
        return frequency**2 + acceleration_x / separation

    if not np.any(active):
        return state_at(kepler_frequency), kepler_frequency
    residual_tolerance = 1e-13 * kepler_frequency**2
    if abs(force_balance(kepler_frequency)) <= residual_tolerance:
        return state_at(kepler_frequency), kepler_frequency

    resonance_frequency = 0.5 * np.min(system.omega[active])
    upper_frequency = min(1.1 * kepler_frequency, np.nextafter(resonance_frequency, 0.0))

    # F(z) is strictly concave for z=Omega**2 below the first coupled pole.
    # Its maximum brackets the first root even if a second root makes both
    # original endpoint residuals negative.
    weights = (
        27
        / (2 * system.mu * separation**8)
        * (system.c[active] * system.companion_mass[active]) ** 2
    )

    def slope_in_frequency_squared(z):
        return 1 - float(np.sum(weights / (system.omega[active] ** 2 - 4 * z) ** 2))

    if (
        upper_frequency <= kepler_frequency
        or slope_in_frequency_squared(kepler_frequency**2) <= 0
    ):
        raise ValueError("No weak-tide circular root on the selected branch")

    root_tolerances = {"xtol": np.finfo(float).tiny, "rtol": 1e-13}
    if slope_in_frequency_squared(upper_frequency**2) < 0:
        maximum = root_scalar(
            slope_in_frequency_squared,
            bracket=(kepler_frequency**2, upper_frequency**2),
            **root_tolerances,
        ).root
        upper_frequency = np.sqrt(maximum)

    if abs(force_balance(upper_frequency)) <= residual_tolerance:
        return state_at(upper_frequency), upper_frequency
    if force_balance(upper_frequency) < 0:
        raise ValueError("No weak-tide circular root on the selected branch")

    frequency = root_scalar(
        force_balance, bracket=(kepler_frequency, upper_frequency), **root_tolerances
    ).root
    return state_at(frequency), frequency


def _nonlinear_circular_orbit(system, separation):
    """Solve the rotating pattern and radial force balance simultaneously.

    A full STF multiplet rotates via [Jz,U]. The rotating-frame equation is
    -mode_acceleration + Omega² [Jz,[Jz,U]] = 0.
    """
    from .system import BinarySystem

    linear = BinarySystem(*system.stars)
    guess, omega0 = periodic_circular_orbit(linear, separation)
    _, _, u0, _ = linear.unpack(guess)
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 0.]])
    commutators = np.einsum("ij,ajk->aik", rotation, BASIS) - np.einsum("aij,jk->aik", BASIS, rotation)
    generator = np.einsum("aij,bij->ab", BASIS, commutators)
    generator_squared = generator @ generator
    position = np.array([separation, 0., 0.])
    coordinate_scale = max(np.max(np.abs(u0)), 1e-14)

    def residual(variables):
        u = variables[:-1].reshape(u0.shape) * coordinate_scale
        omega_squared = variables[-1] * omega0**2
        modes = (-system.mode_acceleration(position, u)
                 + omega_squared * (u @ generator_squared.T))
        orbit = omega_squared + system.acceleration(position, u)[0] / separation
        return np.r_[ (modes / (system.omega[:, None]**2 * coordinate_scale)).ravel(), orbit / omega0**2 ]

    solution = root(residual, np.r_[u0.ravel() / coordinate_scale, 1.], tol=1e-11)
    if np.max(np.abs(residual(solution.x))) > 1e-8 or solution.x[-1] <= 0:
        raise ValueError("Nonlinear circular weak-tide branch did not converge")
    omega = omega0 * np.sqrt(solution.x[-1])
    active = system.c > 0
    if np.any(active) and 2 * omega >= np.min(system.omega[active]):
        raise ValueError("Nonlinear circular branch crosses a retained-mode resonance")
    u = solution.x[:-1].reshape(u0.shape) * coordinate_scale
    state = from_position_velocity(system, position, [0., omega * separation, 0.])
    state[system.u_slice] = u.ravel()
    state[system.p_slice] = (omega * (u @ generator.T)).ravel()
    return state, omega

"""Energy, angular momentum, and deformation measured on saved trajectories.

These functions evaluate observables. They do not advance the equations.
The input state array has shape (state dimension, number of samples).
All returned diagnostic arrays place time on their first axis.
"""

import numpy as np

from .tensors import BASIS, to_tensor


def _surface_displacements(system, u):
    """Return sampled and all-direction bounds on |xi_surface|/R_star.

    The estimate samples fourteen directions. The bound combines a radial
    spectral norm with the horizontal tensor's eigenvalue spread. Both are
    evaluated only at the supplied output times.
    """
    sample_count = u.shape[0]
    sampled = np.zeros((sample_count, 2))
    upper_bound = np.zeros_like(sampled)
    cube_diagonals = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    ) / np.sqrt(3)
    directions = np.concatenate((np.eye(3), -np.eye(3), cube_diagonals))

    for star_index, star in enumerate(system.stars):
        selected = system.owner == star_index
        normalization = np.sqrt((8 * np.pi / 15) * star.mass * star.radius**2 * star.N)
        eigenfunction_sign = np.where(star.D < 0, -1.0, 1.0)
        q = u[:, selected] * (eigenfunction_sign / normalization)[None, :, None]

        radial = np.einsum("tka,k,aij->tij", q, star.xi_r[:, -1], BASIS)
        horizontal = np.einsum("tka,k,aij->tij", q, star.xi_h[:, -1], BASIS)
        radial_times_direction = np.einsum("tij,dj->tdi", radial, directions)
        horizontal_times_direction = np.einsum("tij,dj->tdi", horizontal, directions)
        radial_scalar = np.einsum("tdi,di->td", radial_times_direction, directions)
        horizontal_scalar = np.einsum("tdi,di->td", horizontal_times_direction, directions)

        # xi/R_star = (s.radial.s)s + 2[horizontal.s - (s.horizontal.s)s].
        displacement = radial_scalar[..., None] * directions + 2 * (
            horizontal_times_direction - horizontal_scalar[..., None] * directions
        )
        sampled[:, star_index] = np.linalg.norm(displacement, axis=2).max(axis=1)

        radial_bound = np.max(np.abs(np.linalg.eigvalsh(radial)), axis=1)
        horizontal_eigenvalues = np.linalg.eigvalsh(horizontal)
        horizontal_spread = horizontal_eigenvalues[:, -1] - horizontal_eigenvalues[:, 0]
        upper_bound[:, star_index] = np.sqrt(radial_bound**2 + horizontal_spread**2)

    return sampled, upper_bound


def compute_diagnostics(system, times, states):
    """Evaluate the observables used in the saved results and figures.

    Energy conservation requires E_orb + E_modes + E_interaction.
    Angular momentum conservation requires J_orb + J_modes.
    Eccentricity is the instantaneous Kepler osculating eccentricity.
    """
    sample_count = len(times)
    position = states[:3].T
    velocity = states[3:6].T
    separation = np.linalg.norm(position, axis=1)
    direction = position / separation[:, None]
    u = states[system.u_slice].T.reshape(sample_count, system.n_modes, 5)
    p = states[system.p_slice].T.reshape(sample_count, system.n_modes, 5)

    # Mode energy, first by radial mode and then by star.
    energy_per_mode = 0.5 * np.sum(p * p + system.omega[None, :, None] ** 2 * u * u, axis=2)
    energy_per_star = np.column_stack(
        [energy_per_mode[:, system.owner == star_index].sum(axis=1) for star_index in (0, 1)]
    )
    harmonic_energy_per_star = energy_per_star.copy()
    cubic_energy_per_star = np.zeros_like(energy_per_star)
    quartic_energy_per_star = np.zeros_like(energy_per_star)
    if system.nonlinear is not None:
        cubic_energy_per_star = np.column_stack([
            coefficients.cubic_energy(u[:, system.owner == index])
            for index, coefficients in enumerate(system.nonlinear)
        ])
        quartic_energy_per_star = np.column_stack([
            coefficients.quartic_energy(u[:, system.owner == index])
            for index, coefficients in enumerate(system.nonlinear)
        ])
        energy_per_star += cubic_energy_per_star + quartic_energy_per_star

    # Q_A,a = sum_n c_An u_An,a, with arrays shaped (time, star, component).
    quadrupole_components = np.stack(
        [
            np.einsum(
                "k,tka->ta",
                system.c[system.owner == star_index],
                u[:, system.owner == star_index],
            )
            for star_index in (0, 1)
        ],
        axis=1,
    )
    quadrupoles = np.einsum("tAa,aij->tAij", quadrupole_components, BASIS)
    if system.nonlinear is not None:
        for index, coefficients in enumerate(system.nonlinear):
            quadrupoles[:, index] += coefficients.quadrupole(u[:, system.owner == index])
        quadrupole_components = np.einsum("tAij,aij->tAa", quadrupoles, BASIS)

    unit_mass_field = (-3 / separation[:, None] ** 3) * np.einsum(
        "ti,aij,tj->ta", direction, BASIS, direction
    )
    interaction_energy = 0.5 * np.sum(
        quadrupole_components * unit_mass_field[:, None, :] * system.mass[None, ::-1, None],
        axis=(1, 2),
    )
    orbital_energy = (
        0.5 * system.mu * np.sum(velocity * velocity, axis=1)
        - np.prod(system.mass) / separation
    )

    orbital_angular_momentum = system.mu * np.cross(position, velocity)
    u_tensor = to_tensor(u)
    p_tensor = to_tensor(p)
    # J_n,k = 2 epsilon_kij u_n,iL p_n,jL. Cross the i,j axes and sum L.
    angular_momentum_per_mode = 2 * np.sum(np.cross(u_tensor, p_tensor, axis=2), axis=3)
    mode_angular_momentum = angular_momentum_per_mode.sum(axis=1)

    eccentricity_vector = (
        np.cross(velocity, np.cross(position, velocity)) / system.total_mass - direction
    )
    rms_displacement = np.column_stack(
        [
            np.sqrt(
                np.sum(u[:, system.owner == star_index] ** 2, axis=(1, 2))
                / (star.mass * star.radius**2)
            )
            for star_index, star in enumerate(system.stars)
        ]
    )
    surface_sampled, surface_bound = _surface_displacements(system, u)
    stellar_radii = np.array([star.radius for star in system.stars])
    binding_energies = np.array([star.binding_energy for star in system.stars])
    enclosure_gap = separation - np.sum((1 + surface_bound) * stellar_radii, axis=1)

    result = {
        "separation": separation,
        "radial_velocity": np.sum(direction * velocity, axis=1),
        "E_orb": orbital_energy,
        "E_modes": energy_per_star,
        "E_interaction": interaction_energy,
        "E_total": orbital_energy + interaction_energy + energy_per_star.sum(axis=1),
        "J_orb": orbital_angular_momentum,
        "J_modes": mode_angular_momentum,
        "J_total": orbital_angular_momentum + mode_angular_momentum,
        "eccentricity": np.linalg.norm(eccentricity_vector, axis=1),
        "quadrupoles": quadrupoles,
        "rms_displacement_fraction": rms_displacement,
        "surface_displacement_sampled": surface_sampled,
        "surface_displacement_upper_bound": surface_bound,
        "surface_enclosure_gap": enclosure_gap,
        "mode_binding_fraction": energy_per_star / binding_energies,
    }
    if system.nonlinear is not None:
        result["E_modes_harmonic"] = harmonic_energy_per_star
        result["E_modes_cubic"] = cubic_energy_per_star
        result["E_modes_quartic"] = quartic_energy_per_star
    return result

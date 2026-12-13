"""Independent prescribed-orbit linear-response check, run from any directory."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp, simpson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "binary_tides.py").exists() else HERE.parent / "PerTDE-binary"


def main():
    with np.load(ROOT / "results/capture_point_mass.npz") as z:
        point_time = z["t"].copy()
        point_state = z["y"].copy()
    with np.load(ROOT / "results/capture.npz") as z:
        coupled_time = z["t"].copy()
        coupled_state = z["y"].copy()
    with np.load(ROOT / "data/MAMS0p15Msun.npz") as z:
        m, r = float(z["mass_msun"]), float(z["radius_rsun"])
        omega = z["omega"].copy()
        orders = z["n_pg"].copy()
        c = np.sqrt(32 * np.pi / 15 * m * r**2 * z["D"]**2 / z["N"])
    nm = len(omega)
    duration = float(point_time[-1])

    def orbit_rhs(t, y):
        return np.r_[y[3:], -2*m*y[:3]/np.linalg.norm(y[:3])**3]

    # Reintegrate a strictly point-mass orbit to obtain a smooth driving field.
    # The endpoint time is exactly the saved control's outward R=R0 crossing.
    orbit = solve_ivp(orbit_rhs, (0, duration), point_state[:, 0],
                      method="DOP853", rtol=2e-13, atol=2e-15,
                      max_step=0.01, dense_output=True)

    def force(t):
        """Independent Cartesian STF projection of -c E/2, no solver helpers."""
        xyz = orbit.sol(t)[:3]
        radius = np.linalg.norm(xyz, axis=0)
        x, y, z = xyz/radius
        nn = np.stack(((-x*x-y*y+2*z*z)/np.sqrt(6),
                       (x*x-y*y)/np.sqrt(2), np.sqrt(2)*x*y,
                       np.sqrt(2)*x*z, np.sqrt(2)*y*z), axis=-1)
        geometric = 1.5*m*nn/radius[..., None]**3
        return geometric[..., None, :] * c[:, None]

    def modal_rhs(t, y):
        u, p = y.reshape(2, nm, 5)
        return np.stack((p, -omega[:, None]**2*u+force(t))).ravel()

    response = solve_ivp(modal_rhs, (0, duration), np.zeros(10*nm),
                         method="DOP853", rtol=2e-13, atol=2e-16,
                         max_step=0.006, dense_output=False)
    ode_u, ode_p = response.y[:, -1].reshape(2, nm, 5)
    ode_energy = 0.5*np.sum(ode_p**2+omega[:, None]**2*ode_u**2, axis=1)
    f_index = int(np.flatnonzero(orders == 0)[0])

    records = []
    for samples in (32769, 65537, 131073):
        t = np.linspace(0, duration, samples)
        driving = force(t)
        u, p = [], []
        # With u(0)=p(0)=0, p+i*w*u = exp(i*w*T) int_0^T F exp(-i*w*t)dt.
        # No infinite-separation limit or outgoing-time substitution is used.
        for k, w in enumerate(omega):
            integral = simpson(driving[:, k] * np.exp(-1j*w*t[:, None]), x=t, axis=0)
            amplitude = np.exp(1j*w*duration)*integral
            p.append(amplitude.real)
            u.append(amplitude.imag/w)
        u, p = np.array(u), np.array(p)
        energies = 0.5*np.sum(p**2+omega[:, None]**2*u**2, axis=1)
        denominator = np.linalg.norm(np.r_[omega[f_index]*ode_u[f_index], ode_p[f_index]])
        records.append({
            "samples": samples,
            "f_mode_energy_one_star": float(energies[f_index]),
            "f_mode_energy_relative_error_vs_ode": float(abs(energies[f_index]/ode_energy[f_index]-1)),
            "f_mode_phase_space_relative_error_vs_ode": float(np.linalg.norm(np.r_[omega[f_index]*(u[f_index]-ode_u[f_index]), p[f_index]-ode_p[f_index]])/denominator),
            "all_modes_energy_one_star": float(energies.sum()),
            "all_modes_energy_relative_error_vs_ode": float(abs(energies.sum()/ode_energy.sum()-1)),
        })

    # Coupled response has a DIFFERENT outgoing time, matched by R=R0, not index.
    # Extract all modes for star 1 and evaluate its actual canonical mode energy.
    coordinates = (len(coupled_state)-6)//2
    coupled_u = coupled_state[6:6+coordinates, -1].reshape(2*nm, 5)[:nm]
    coupled_p = coupled_state[6+coordinates:, -1].reshape(2*nm, 5)[:nm]
    coupled_energy = 0.5*np.sum(coupled_p**2+omega[:, None]**2*coupled_u**2, axis=1)
    result = {
        "units": "G=M_sun=R_sun=1",
        "interval_note": "Modal ODE and Fourier quadrature use identical [0, saved point-mass outward R=R0 time]. Coupled energies are separately evaluated at their own outward R=R0 time.",
        "point_mass_duration": duration,
        "coupled_duration": float(coupled_time[-1]),
        "reintegrated_point_mass_outbound_radius_error": float(np.linalg.norm(orbit.y[:3,-1])-np.linalg.norm(point_state[:3,0])),
        "reintegrated_point_mass_max_saved_position_error": float(np.max(np.linalg.norm(orbit.sol(point_time)[:3]-point_state[:3],axis=0))),
        "initial_position_difference": float(np.linalg.norm(coupled_state[:3,0]-point_state[:3,0])),
        "initial_velocity_difference": float(np.linalg.norm(coupled_state[3:6,0]-point_state[3:6,0])),
        "prescribed_f_energy_one_star_ode": float(ode_energy[f_index]),
        "prescribed_all_modes_energy_one_star_ode": float(ode_energy.sum()),
        "coupled_f_energy_one_star": float(coupled_energy[f_index]),
        "coupled_all_modes_energy_one_star": float(coupled_energy.sum()),
        "coupled_f_energy_fractional_change_vs_prescribed": float(coupled_energy[f_index]/ode_energy[f_index]-1),
        "coupled_all_modes_energy_fractional_change_vs_prescribed": float(coupled_energy.sum()/ode_energy.sum()-1),
        "quadrature_convergence": records,
        "prescribed_mode_energies_one_star": ode_energy.tolist(),
        "coupled_mode_energies_one_star": coupled_energy.tolist(),
        "ode_f_u": ode_u[f_index].tolist(),
        "ode_f_p": ode_p[f_index].tolist(),
        "finest_fourier_f_u": u[f_index].tolist(),
        "finest_fourier_f_p": p[f_index].tolist(),
        "ode_orbit_nfev": orbit.nfev,
        "ode_modes_nfev": response.nfev,
    }
    path = HERE / "39_prescribed_orbit_response.json"
    path.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

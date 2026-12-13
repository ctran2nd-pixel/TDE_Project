"""Nonlinear dynamics (milestones M3, M6): the Hamiltonian with cubic, quartic and beta terms.

Couplings are matched once for MAMS1Msun (g1, f, p1) and MAMS0p15Msun (f).
"""

import numpy as np
import pytest

from bintides import Binary, TidalBody, load_star
from bintides.couplings import Couplings
from bintides.diagnostics import angular_momenta, energies, energy_rates
from bintides.evolve import evolve
from bintides.invariants import cubic_energy, quartic_energy
from bintides.matching.build import build_couplings
from bintides.stf import BASIS
from bintides.system import mode_force, rhs


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    b1 = TidalBody.from_star(load_star("MAMS1Msun"), kind=[-1, 0, 1])
    b2 = TidalBody.from_star(load_star("MAMS0p15Msun"), kind=[0])
    # Direct quartic matching is explicitly exploratory for this historical
    # multi-mode fixture: its background fails the strict production gate.
    c1, _ = build_couplings(b1, order=4, eos="fixed_gamma", quartic_closure="fixed_gamma",
                            gate_functional_tol=2e-2, gate_variational_tol=2e-2)
    c2, _ = build_couplings(b2, order=4, eos="fixed_gamma", quartic_closure="fixed_gamma",
                            gate_functional_tol=2e-2, gate_variational_tol=2e-2)
    return b1, b2, c1, c2


@pytest.fixture(scope="module")
def binary(pair):
    b1, b2, c1, c2 = pair
    return Binary(b1, b2, nonlinear=(c1, c2))


def _state(binary, seed=0, amp=3e-3):
    rng = np.random.default_rng(seed)
    orbit = [3.0, 0.4, 0.1, 0.05, 0.6, 0.02]
    return np.concatenate([orbit, amp * rng.normal(size=binary.layout.size - 6)])


def test_zero_couplings_reproduce_the_linear_equations(pair):
    b1, b2, _, _ = pair
    lin = Binary(b1, b2)
    zero = Binary(b1, b2, nonlinear=(Couplings.zeros(b1), Couplings.zeros(b2)))
    for seed in range(3):
        y = _state(lin, seed)
        a, b = rhs(lin)(0, y), rhs(zero)(0, y)                  # same terms, different summation order
        assert np.abs(a - b).max() <= 1e-14 * np.abs(a).max()
        assert abs(energies(lin, y).E_total - energies(zero, y).E_total) <= 1e-15 * abs(energies(lin, y).E_orb)


def test_potential_matches_the_coupling_definitions(binary, pair):
    _, _, c1, c2 = pair
    u = _state(binary)[6:6 + 5 * binary.n_modes].reshape(binary.n_modes, 5)
    V = binary.model.potential(u)
    u1 = u[binary.mode_slices[0]]
    assert abs(V[0, 0] - cubic_energy(c1.kappa, u1)) < 1e-14 * abs(V[0, 0])
    assert abs(V[0, 1] - quartic_energy(c1.quartic_a, c1.quartic_b, u1)) < 1e-13 * abs(V[0, 1])


def test_gradient_and_field_force_are_derivatives(binary):
    model = binary.model
    rng = np.random.default_rng(1)
    u = 1e-2 * rng.normal(size=(binary.n_modes, 5))
    field = rng.normal(size=(2, 5))
    h = 1e-6

    def energy(v):
        Q2 = model.quadrupole(v)
        return model.potential(v).sum() + 0.5 * np.sum(Q2 * field)

    g = model.gradient(u) + model.field_force(u, field)
    fd = np.zeros_like(u)
    for idx in np.ndindex(u.shape):
        e = np.zeros_like(u)
        e[idx] = h
        fd[idx] = (energy(u + e) - energy(u - e)) / (2 * h)
    assert np.abs(g - fd).max() < 1e-7 * np.abs(g).max()
    H = model.hessian(u, field)
    gp = model.gradient(u + 1e-6 * np.eye(u.size)[3].reshape(u.shape)) + model.field_force(u + 1e-6 * np.eye(u.size)[3].reshape(u.shape), field)
    assert np.allclose(H[:, 3], ((gp - g) / 1e-6).ravel(), rtol=1e-4, atol=1e-6 * np.abs(H).max())


def test_hamiltonian_is_conserved_by_the_flow(binary):
    """dH/dt = grad H . f(y) with grad H by finite differences of the energy function."""
    f = rhs(binary)
    for seed in range(2):
        y = _state(binary, seed)
        dy = f(0, y)
        H = lambda z: float(energies(binary, z).E_total)
        h = 1e-7
        dH = (H(y + h * dy) - H(y - h * dy)) / (2 * h)
        scale = np.abs(dy).max() * np.abs(y).max()
        assert abs(dH) < 1e-6 * scale
        assert abs(float(energy_rates(binary, y).E_total)) < 1e-12 * scale


def test_angular_momentum_is_conserved_by_the_flow(binary):
    f = rhs(binary)
    y = _state(binary, 2)
    dy = f(0, y)
    h = 1e-6
    J = lambda z: angular_momenta(binary, z).J_total
    dJ = (J(y + h * dy) - J(y - h * dy)) / (2 * h)
    assert np.abs(dJ).max() < 1e-7 * np.abs(J(y)).max()


def test_rotation_covariance(binary):
    from scipy.spatial.transform import Rotation
    rot = Rotation.random(random_state=3).as_matrix()
    D = np.einsum("aij,ik,jl,bkl->ab", BASIS, rot, rot, BASIS)      # rotation on STF components
    y = _state(binary, 4)
    layout = binary.layout
    R, V, u, p = layout.unpack(y)

    def rotate(R, V, u, p):
        return layout.pack(rot @ R, rot @ V, u @ D.T, p @ D.T)

    f = rhs(binary)
    lhs = f(0, rotate(R, V, u, p))
    Rd, Vd, ud, pd = layout.unpack(f(0, y))
    assert np.allclose(lhs, rotate(Rd, Vd, ud, pd), rtol=1e-12, atol=1e-14 * np.abs(lhs).max())


def test_time_reversal(binary):
    y = _state(binary, 5)
    t_end = 2.0
    fwd = evolve(binary, y, t_end, samples=3, rtol=1e-11, atol=1e-13)
    R, V, u, p = binary.layout.unpack(fwd.y[:, -1])
    back = evolve(binary, binary.layout.pack(R, -V, u, -p), t_end, samples=3, rtol=1e-11, atol=1e-13)
    R2, V2, u2, p2 = binary.layout.unpack(back.y[:, -1])
    assert np.allclose(binary.layout.pack(R2, -V2, u2, -p2), y, rtol=0, atol=1e-8 * np.abs(y).max())


def test_energy_conservation_along_a_trajectory(binary):
    y = _state(binary, 6)
    e0 = energies(binary, y)
    scale = abs(e0.E_orb) + e0.E_modes_total
    drift = []
    for rtol in (1e-10, 1e-12):
        traj = evolve(binary, y, 20.0, samples=201, rtol=rtol, atol=rtol * 1e-2)
        E = energies(binary, traj).E_total
        drift.append(np.abs(E - E[0]).max())
    assert drift[1] < 2e-10 * scale                    # integration error only:
    assert drift[1] < 0.1 * drift[0]                   # it falls with the tolerance


def test_amplitude_dependent_frequency_of_one_multiplet(pair):
    """Landau-Lifshitz: omega_A = omega + (3 gamma/(8 omega) - 5 alpha^2/(12 omega^3)) A^2 along B_0."""
    from bintides.nonlinear import NonlinearModel
    _, b2, _, c2 = pair
    w = b2.omega[0]
    k, a = c2.kappa[0, 0, 0], c2.quartic_a[0, 0, 0, 0]
    alpha, gamma = k / (2 * np.sqrt(6)), a / 6
    model = NonlinearModel((slice(0, 1), slice(1, 1)), (c2, None))
    for A in (2.5e-4, 5e-4):
        assert abs(alpha) * A / w**2 < 0.02                           # turning point = amplitude to O(A^2)
        u0 = np.zeros((1, 5))
        u0[0, 0] = A
        # integrate the free multiplet alone (no field): u'' = -w^2 u - grad V
        from scipy.integrate import solve_ivp

        def f(t, z):
            u = z[:u0.size].reshape(u0.shape)
            acc = -w**2 * u - model.gradient(u)
            return np.concatenate([z[u0.size:], acc.ravel()])

        T0 = 2 * np.pi / w
        sol = solve_ivp(f, (0, 30 * T0), np.concatenate([u0.ravel(), np.zeros(u0.size)]), method="DOP853",
                        rtol=1e-12, atol=1e-16, dense_output=True)
        t = np.linspace(0, 30 * T0, 300001)
        x = sol.sol(t)[0]
        up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
        tz = t[up] - x[up] * (t[up + 1] - t[up]) / (x[up + 1] - x[up])
        period = np.mean(np.diff(tz))
        # amplitude of the cos part: A is the turning point, the LL amplitude differs at O(A^2)
        shift = 2 * np.pi / period - w
        predicted = (3 * gamma / (8 * w) - 5 * alpha**2 / (12 * w**3)) * A**2
        assert abs(shift / predicted - 1) < 0.05


# ----------------------------------------------------------------------
# static response, adiabatic start, validity monitor
# ----------------------------------------------------------------------
def test_nonlinear_static_response_is_an_equilibrium_and_scales(binary, pair):
    from bintides.system import static_response, static_response_nonlinear
    b1, b2, c1, c2 = pair
    lin = Binary(b1, b2)
    R = np.array([3.0, 0.0, 0.0])
    u, H = static_response_nonlinear(binary, R)
    V = np.zeros(3)
    assert np.abs(mode_force(binary, R, u)).max() < 1e-12 * np.abs(binary.omega[:, None]**2 * u).max()
    assert np.linalg.eigvalsh(H)[0] > 0
    # the nonlinear correction grows linearly with the field strength (relative to the linear response)
    rel = []
    for sep in (6.0, 6.0 * 2 ** (1 / 3)):                         # field ratio 2
        Rs = np.array([sep, 0.0, 0.0])
        un, _ = static_response_nonlinear(binary, Rs)
        ul = static_response(lin, Rs)
        rel.append(np.linalg.norm(un - ul) / np.linalg.norm(ul))
    assert abs(rel[0] / rel[1] - 2) < 0.05


def test_static_fold_is_refused(pair):
    from bintides.system import StaticResponseError, static_response_nonlinear
    b1, b2, c1, _ = pair
    n = c1.n_modes
    soft = Couplings(n_pg=c1.n_pg, fingerprint=c1.fingerprint, beta=c1.beta, kappa=c1.kappa,
                     quartic_a=-1e12 * np.ones((n,) * 4), quartic_b=np.zeros((n,) * 4))
    soft_binary = Binary(b1, b2, nonlinear=(soft, None))
    with pytest.raises(StaticResponseError):
        static_response_nonlinear(soft_binary, np.array([2.0, 0.0, 0.0]))


def test_adiabatic_start_is_in_static_equilibrium(binary):
    from bintides.initial import from_position_velocity
    R, V = np.array([4.0, 0.3, 0.0]), np.array([0.0, 0.5, 0.05])
    y = from_position_velocity(binary, R, V, modes="adiabatic")
    _, _, u, p = binary.layout.unpack(y)
    assert np.abs(mode_force(binary, R, u)).max() < 1e-12 * np.abs(binary.omega[:, None]**2 * u).max()
    # p is the rate of the static state along the orbit: compare with a finite difference
    from bintides.system import static_response_nonlinear
    h = 1e-5
    du = (static_response_nonlinear(binary, R + h * V)[0] - static_response_nonlinear(binary, R - h * V)[0]) / (2 * h)
    assert np.abs(p - du).max() < 1e-6 * np.abs(du).max()


def test_validity_monitor_stops_the_run(binary):
    """Modes start at rest; the tide excites them and |V3|/V2 grows past a small limit."""
    y = _state(binary, 7, amp=0.0)
    traj = evolve(binary, y, 50.0, samples=11, validity_limit=1e-6)
    assert traj.termination == "validity_limit" and traj.t[-1] < 50.0
    assert traj.solver["validity_limit"] == 1e-6
    with pytest.raises(ValueError):
        evolve(Binary(*binary.bodies), y, 1.0, validity_limit=0.1)

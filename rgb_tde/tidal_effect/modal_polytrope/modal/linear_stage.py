"""pertde stage one in the mode basis: driven, uncoupled oscillators  M (c'' + Omega^2 c) = -T : S."""
import numpy as np
from scipy.integrate import solve_ivp


def linear_run(model, orbit, omega2, t0, t1, n_out=2000, rtol=1e-10):
    """Integrate the linear stage. omega2: per-field omega^2 (0 for toroidal). Returns t, c, cd, E_osc."""
    M, Minv = model.M, model.Minv
    K = M @ np.diag(omega2)
    nb = len(omega2)

    def rhs(t, y):
        c, cd = y[:nb], y[nb:]
        T = orbit(t)['T']
        F = -np.einsum('kl,akl->a', T, model.S)
        return np.concatenate([cd, Minv @ (F - K @ c)])
    ts = np.linspace(t0, t1, n_out)
    s = solve_ivp(rhs, [t0, t1], np.zeros(2 * nb), t_eval=ts, rtol=rtol, atol=1e-14, method='DOP853')
    c, cd = s.y[:nb].T, s.y[nb:].T
    E = 0.5 * np.einsum('ta,ab,tb->t', cd, M, cd) + 0.5 * np.einsum('ta,ab,tb->t', c, K, c)
    return s.t, c, cd, E

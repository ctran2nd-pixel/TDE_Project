"""Time integration of the nonlinear modal model, and energy diagnostics."""
import numpy as np
from scipy.stats import qmc

from .orbit import DE


def nonlinear_run(model, orbit, c0, cd0, t0, t1, save_times, dt_max=0.02, selfgrav_off_at=None,
                  det_floor=0.05, log=None):
    """RK4. Self-gravity is on until ``selfgrav_off_at`` (if given). Returns dict of arrays at save_times."""
    nb = len(c0)
    c, cd, t = np.array(c0, float), np.array(cd0, float), float(t0)
    save = sorted(s for s in save_times if t0 - 1e-12 <= s <= t1 + 1e-12)
    out = dict(t=[], c=[], cd=[], cdd_int=[], mindet=[], foldmass=[], Fp=[], Fg=[])

    def internal(cc, tt):
        sg = selfgrav_off_at is None or tt < selfgrav_off_at
        model.selfgrav = sg
        Fp, Fg, det = model.internal_force(cc, det_floor=det_floor, parts=True)
        F = Fp + Fg - (model.F0 if sg else 0.0)
        return F, Fp, Fg, det

    def acc(tt, cc):
        F, Fp, Fg, det = internal(cc, tt)
        T = orbit(tt)['T']
        return model.Minv @ (F + model.tidal_force(cc, T)), (F, Fp, Fg, det)

    def record(tt, cc, ccd):
        _, (F, Fp, Fg, det) = acc(tt, cc)
        out['t'].append(tt); out['c'].append(cc.copy()); out['cd'].append(ccd.copy())
        out['cdd_int'].append(model.Minv @ F); out['mindet'].append(det.min())
        out['foldmass'].append(model.m[det < det_floor].sum()); out['Fp'].append(Fp); out['Fg'].append(Fg)

    k = 0
    while k < len(save) and abs(save[k] - t) < 1e-12:
        record(t, c, cd); k += 1
    nstep = 0
    while t < t1 - 1e-12:
        dt = min(dt_max, t1 - t)
        if k < len(save) and t + dt > save[k] - 1e-12:
            dt = save[k] - t
    def check_state(label, tt, cc, vv):
        if not np.isfinite(cc).all() or not np.isfinite(vv).all():
            print(f"\nNON-FINITE STATE: {label}")
            print("Time:", tt)
            print("Max |c|:", np.nanmax(np.abs(cc)))
            print("Max |cd|:", np.nanmax(np.abs(vv)))
            raise FloatingPointError(f"Non-finite RK4 state at {tt}")

    a1, _ = acc(t, c)
    k1x, k1v = cd, a1
    check_state("RK4 stage 1", t, c, cd)
        
    a2, _ = acc(t + dt / 2, c + dt / 2 * k1x)
    k2x, k2v = cd + dt / 2 * k1v, a2
    check_state("RK4 stage 2", t + dt / 2, c + dt / 2 * k1x, k2x)
        
    a3, _ = acc(t + dt / 2, c + dt / 2 * k2x)
    k3x, k3v = cd + dt / 2 * k2v, a3
    check_state("RK4 stage 3", t + dt / 2, c + dt / 2 * k2x, k3x)
        
    a4, _ = acc(t + dt, c + dt * k3x)
    k4x, k4v = cd + dt * k3v, a4
    check_state("RK4 stage 4", t + dt, c + dt * k3x, k4x)
    c = c + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
    cd = cd + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    t += dt; nstep += 1
    while k < len(save) and abs(t - save[k]) < 1e-9:
        record(t, c, cd); k += 1
        if log:
            log(f"t={t:+.4f}  mindet={out['mindet'][-1]:.3f}  fold={out['foldmass'][-1]:.1e}")
    return {key: np.array(v) for key, v in out.items()}


class EnergySampler:
    """Dense Sobol sample of Lagrangian points (equal mass) for dM/d eps histograms."""

    def __init__(self, bg, basis, npow=17, seed=3):
        r = np.linspace(0, bg.x[-1], 20001)
        mr = np.interp(r, bg.x, bg.m) / bg.m[-1]
        u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(npow)
        rr = np.interp(u[:, 0], mr, r)
        ct = 2 * u[:, 1] - 1; st = np.sqrt(1 - ct ** 2); ph = 2 * np.pi * u[:, 2]
        self.a = np.stack([rr * st * np.cos(ph), rr * st * np.sin(ph), rr * ct], 1)
        self.XI, _ = basis.evaluate(self.a, grad=False)

    def eps(self, orb, c, cd, include_u=True):
        """eps - eps_cm = V . u - a_cm . x (first order in x/r), in units of Delta eps."""
        x = self.a + np.einsum('a,aik->ik', c, self.XI)
        e = -x @ orb['a']
        if include_u:
            e = e + np.einsum('a,aik->ik', cd, self.XI) @ orb['v']
        return e / DE

    def eps_dot(self, orb, cdd_int):
        return np.einsum('a,aik->ik', cdd_int, self.XI) @ orb['v'] / DE

    def eps_exact_frozen(self, orb, c, rstar=1.0):
        """pertde stage two: exact potential difference, all elements moving with V (u ignored)."""
        x = self.a + np.einsum('a,aik->ik', c, self.XI)
        X = orb['X']
        return (-orb_qm(orb) / np.linalg.norm(X[None] + x, axis=1) + orb_qm(orb) / np.linalg.norm(X)) / DE


def orb_qm(orb):
    return orb['r'] ** 2 * np.linalg.norm(orb['a'])


EDGES = np.linspace(-1.5, 1.5, 501)
EPS = 0.5 * (EDGES[1:] + EDGES[:-1])


def curve(e, edges=EDGES):
    h, _ = np.histogram(e, bins=edges)
    return h / len(e) / (edges[1] - edges[0])


def kappa1(e, edot):
    U = np.empty(len(e)); U[np.argsort(e)] = 2 * (np.arange(len(e)) + 0.5) / len(e) - 1
    return 3 * np.mean(U * edot)


def nonlinear_run_adaptive(model, orbit, c0, cd0, t0, t1, save_times, det_floor=1e-4, rtol=1e-6, atol=1e-8,
                           max_step=0.02, log=None, checkpoint=None):
    """Adaptive (RK45 with error control) version; resolves the compression bounce at pericentre."""
    from scipy.integrate import solve_ivp
    nb = len(c0)
    ncall = [0]

    def rhs(t, y):
        c, cd = y[:nb], y[nb:]
        model.selfgrav = True
        Fp, Fg, det = model.internal_force(c, det_floor=det_floor, parts=True)
        F = Fp + Fg - model.F0 + model.tidal_force(c, orbit(t)['T'])
        ncall[0] += 1
        return np.concatenate([cd, model.Minv @ F])
    save = np.array(sorted(s for s in save_times if t0 <= s <= t1))
    out = dict(t=[], c=[], cd=[], cdd_int=[], mindet=[], foldmass=[], nfev=[])
    y = np.concatenate([c0, cd0]); t = t0
    for ts in save:
        s = solve_ivp(rhs, [t, ts], y, method='RK45', rtol=rtol, atol=atol, max_step=max_step)
        if not s.success:
            if log: log(f'integration stopped at t={s.t[-1]:.4f}: {s.message}')
            break
        y = s.y[:, -1]; t = ts
        c, cd = y[:nb], y[nb:]
        Fp, Fg, det = model.internal_force(c, det_floor=det_floor, parts=True)
        out['t'].append(t); out['c'].append(c.copy()); out['cd'].append(cd.copy())
        out['cdd_int'].append(model.Minv @ (Fp + Fg - model.F0)); out['mindet'].append(det.min())
        out['foldmass'].append(model.m[det < 0].sum()); out['nfev'].append(ncall[0])
        if log:
            log(f't={t:+.4f}  mindet={det.min():+.4f}  folded={model.m[det < 0].sum():.1e}  calls={ncall[0]}')
        if checkpoint:
            checkpoint({k: np.array(v) for k, v in out.items()})
    return {k: np.array(v) for k, v in out.items()}

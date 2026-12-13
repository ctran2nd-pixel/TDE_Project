"""Step 2. Modal (oscillation-eigenfunction) model of the n = 1.5, beta = 1 disruption.

    python run_poly.py [ngrav=64] [--noSG]

Runs (all saved every 3.5 min from pericentre to +70 min):
  lin : linear modes only (pertde stage one), integrated from 10 r_t
  A   : linear until pertde's t_TDE, then nonlinear          (starts from a folded state -> fails)
  A2  : linear until min det J = 0.5, then nonlinear
  B   : nonlinear from -90 min                                (the reference run)
  D   : B with self-gravity switched off at pericentre       (only with --noSG)
Units: G = M_star = R_star = 1; time unit t* = TMIN minutes for the Sun.
"""
import sys, time, pickle, numpy as np
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.engine import ModalModel
from modal.orbit import Orbit, TMIN
from modal.linear_stage import linear_run
from modal.run import nonlinear_run

args = [a for a in sys.argv[1:] if not a.startswith('--')]
NG = int(args[0]) if args else 64
BETA = 1.0
GAMMA_NOTE = 'pertde threshold E_Q = gamma |U|; 0.3407 puts t_TDE at pericentre for beta = 0.9 (full disruption)'
GAMMA = 0.3407
T0 = time.time()
log = lambda s: print(f'[{time.time()-T0:6.0f}s] {s}', flush=True)
bg = Background.polytrope(1.5, npts=3000)
B = pickle.load(open(BASIS, 'rb')); basis = B['basis']
mm = ModalModel(bg, basis, ngrav=NG)
w2 = np.array([bf.omega ** 2 for bf in basis.fields])
orb = Orbit(BETA)
log(f'model ready: {len(basis)} fields, N={len(mm.a)}, F0 max {np.abs(mm.F0).max():.2e}')

t_far = orb.time_at_radius(10 * orb.rt)
tl, cl, cdl, El = linear_run(mm, orb, w2, t_far, 70 / TMIN, n_out=6001)
i = np.flatnonzero(El / (6 / 7) > GAMMA)[0]
t_tde = tl[i - 1] + (GAMMA * 6 / 7 - El[i - 1]) / (El[i] - El[i - 1]) * (tl[i] - tl[i - 1])
log(f't_TDE = {t_tde*TMIN:.2f} min')
_, cl2, cdl2, El2 = linear_run(mm, orb, w2, t_far, t_tde, n_out=2)
c_tde, cd_tde = cl2[-1], cdl2[-1]

save = sorted(set(np.round(np.concatenate([np.arange(0, 70.01, 3.5), [t_tde * TMIN]]), 6)))
save_t = np.array(save) / TMIN
res = dict(t_tde=t_tde, gamma=GAMMA, lin=dict(t=tl, c=cl, cd=cdl, E=El), c_tde=c_tde, cd_tde=cd_tde, ngrav=NG)

# A: switch to nonlinear at t_TDE
log('run A (linear -> nonlinear at t_TDE)')
res['A'] = nonlinear_run(mm, orb, c_tde, cd_tde, t_tde, 70 / TMIN, save_t, log=log)
# A2: switch when the linear field first reaches min det J = 0.5 (local breakdown of linear theory)
from scipy.optimize import brentq
def mindet_at(t):
    _, c_, cd_, _ = linear_run(mm, orb, w2, t_far, t, n_out=2)
    return np.linalg.det(mm.J(c_[-1])).min() - 0.5
t_sw = brentq(mindet_at, -40 / TMIN, 0.0, xtol=1e-4)
_, ca, cda, Ea = linear_run(mm, orb, w2, t_far, t_sw, n_out=2)
log(f'A2 switch at {t_sw*TMIN:.2f} min, E/|U| = {Ea[-1]/(6/7):.4f}')
res['t_sw'] = t_sw
res['A2'] = nonlinear_run(mm, orb, ca[-1], cda[-1], t_sw, 70 / TMIN, save_t, log=log)
# B: nonlinear from -90 min
tB = -90 / TMIN
_, cb, cdb, _ = linear_run(mm, orb, w2, t_far, tB, n_out=2)
log('run B (nonlinear from -90 min)')
res['B'] = nonlinear_run(mm, orb, cb[-1], cdb[-1], tB, 70 / TMIN, np.concatenate([[0.0], save_t]), log=log)
# D (optional): B with self-gravity off at pericentre
if '--noSG' in sys.argv:
    j = np.argmin(abs(res['B']['t']))
    log('run D (no self-gravity after pericentre)')
    res['D'] = nonlinear_run(mm, orb, res['B']['c'][j], res['B']['cd'][j], 0.0, 70 / TMIN, save_t,
                             selfgrav_off_at=0.0, log=log)
pickle.dump(res, open(f'{WORK}/runs_g{NG}.pkl', 'wb'))
log('done')

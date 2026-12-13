"""Convergence and switch-time variants for run B / early switches."""
import sys, time, pickle, numpy as np
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.basis import build_basis
from modal.engine import ModalModel
from modal.orbit import Orbit, TMIN
from modal.linear_stage import linear_run
from modal.run import nonlinear_run
from scipy.optimize import brentq
which = sys.argv[1]
T0 = time.time(); log = lambda s: print(f'[{time.time()-T0:6.0f}s] {s}', flush=True)
bg = Background.polytrope(1.5, npts=3000)
if which == 'bigbasis':
    basis, spec = build_basis(bg, {0: 5, 2: 6, 4: 3}, {1: [0, 2, 4], 3: [0, 2]}, w_max=14)
    pickle.dump(dict(basis=basis), open(BASIS_BIG, 'wb'))
    NG = 64
else:
    basis = pickle.load(open(BASIS, 'rb'))['basis']
    NG = 48 if which == 'g48' else 96 if which == 'g96' else 64
mm = ModalModel(bg, basis, ngrav=NG, workers=2)
w2 = np.array([bf.omega ** 2 for bf in basis.fields])
orb = Orbit(1.0); t_far = orb.time_at_radius(10 * orb.rt)
log(f'{which}: {len(basis)} fields, ngrav {NG}')
save_t = np.arange(0, 70.01, 3.5) / TMIN
res = {}
if which in ('bigbasis', 'g48', 'g96'):
    tB = -90 / TMIN
    _, cb, cdb, _ = linear_run(mm, orb, w2, t_far, tB, n_out=2)
    res['B'] = nonlinear_run(mm, orb, cb[-1], cdb[-1], tB, 40 / TMIN, save_t, log=log)
elif which == 'switches':
    for dthr in (0.9, 0.8, 0.7):
        f = lambda t: np.linalg.det(mm.J(linear_run(mm, orb, w2, t_far, t, n_out=2)[1][-1])).min() - dthr
        t_sw = brentq(f, -90 / TMIN, 0.0, xtol=1e-4)
        _, ca, cda, Ea = linear_run(mm, orb, w2, t_far, t_sw, n_out=2)
        log(f'switch at det {dthr}: t = {t_sw*TMIN:.2f} min, E/|U| = {Ea[-1]/(6/7):.4f}')
        res[f'sw{dthr}'] = nonlinear_run(mm, orb, ca[-1], cda[-1], t_sw, 40 / TMIN, save_t, log=None)
        res[f'sw{dthr}_t'] = t_sw
pickle.dump(res, open(f'{WORK}/conv_{which}.pkl', 'wb'))
log('done')

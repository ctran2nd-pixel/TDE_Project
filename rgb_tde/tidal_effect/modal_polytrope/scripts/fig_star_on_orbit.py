"""The star along its orbit: linear modes (pertde stage one) vs the nonlinear modal model, orbital-plane cut."""
import sys, pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.engine import ModalModel
from modal.orbit import Orbit, TMIN
from modal.linear_stage import linear_run
from modal.run import nonlinear_run, EnergySampler

bg = Background.polytrope(1.5, npts=3000)
basis = pickle.load(open(BASIS, 'rb'))['basis']
orb = Orbit(1.0)
SNAP = np.array([-60, -30, -15, 0, 10, 18.56, 35.0])
snap_t = SNAP / TMIN
cache = f'{WORK}/orbit_states.pkl'
try:
    st = pickle.load(open(cache, 'rb'))
except FileNotFoundError:
    mm = ModalModel(bg, basis, ngrav=64)
    w2 = np.array([bf.omega ** 2 for bf in basis.fields])
    t_far = orb.time_at_radius(10 * orb.rt)
    lin = {}
    for t in snap_t:
        _, c, cd, E = linear_run(mm, orb, w2, t_far, t, n_out=2); lin[t] = c[-1]
    tB = -90 / TMIN
    _, cb, cdb, _ = linear_run(mm, orb, w2, t_far, tB, n_out=2)
    R = nonlinear_run(mm, orb, cb[-1], cdb[-1], tB, snap_t[-1], snap_t, log=print)
    st = dict(lin=lin, nl={t: R['c'][np.argmin(abs(R['t'] - t))] for t in snap_t})
    pickle.dump(st, open(cache, 'wb'))

S = EnergySampler(bg, basis, npow=15)
_, DX = basis.evaluate(S.a, grad=True)
det = lambda c: np.linalg.det(np.eye(3)[None] + np.einsum('a,aikl->ikl', c, DX))

plt.rcParams.update({'font.size': 19, 'axes.titlesize': 24})
MAG = 11.0
fig, axs = plt.subplots(1, 2, figsize=(20, 15.5))
tt = np.linspace(-75, 45, 400) / TMIN
path = np.array([orb(t)['X'] for t in tt])
for a, key, title in [(axs[0], 'lin', 'linear modes\n(pertde stage one)'),
                      (axs[1], 'nl', 'modal model\n(nonlinear)')]:
    a.plot(path[:, 0], path[:, 1], color='gray', ls='--', lw=1.5, zorder=0)
    i1, i2 = 95, 108
    a.annotate('', xy=path[i2, :2], xytext=path[i1, :2], arrowprops=dict(arrowstyle='-|>', color='gray', lw=2.5,
               mutation_scale=25), zorder=1)
    a.plot(0, 0, 'o', color='k', ms=26); a.text(0, -22, 'black hole', fontsize=18, ha='center', va='top')
    for t, tm in zip(snap_t, SNAP):
        o = orb(t); X = o['X']
        c = st[key][t]
        x = S.a + np.einsum('a,aik->ik', c, S.XI)
        d = det(c)
        sel = np.abs(x[:, 2]) < 0.15
        o_ = np.argsort(-d[sel])
        sc = a.scatter(X[0] + MAG * x[sel, 0][o_], X[1] + MAG * x[sel, 1][o_], c=np.clip(d[sel][o_], -1, 4),
                       cmap='RdBu', norm=TwoSlopeNorm(vmin=-1, vcenter=1, vmax=4), s=4, zorder=2)
        rh = X[:2] / np.linalg.norm(X[:2])
        ext = MAG * np.abs(x[sel, :2] @ rh).max()
        if abs(tm - 18.56) < 0.1:
            lab, col = r'$t_{\rm TDE}$', 'brown'
        elif tm == 0:
            lab, col = 'pericentre', 'k'
        else:
            lab, col = f'{tm:+g} min', 'k'
        pos = X[:2] + rh * (ext + 22)
        a.text(pos[0], pos[1], lab, ha='left' if rh[0] > -0.2 else 'right', va='center', fontsize=19, color=col)
        fold = (d < 0).mean()
        if key == 'lin' and fold > 0.005:
            q = X[:2] - rh * (ext + 14)
            a.text(q[0], q[1], f'{100*fold:.0f}% folded', ha='right', va='center', fontsize=17, color='#b2182b')
    a.set_aspect('equal'); a.set_xlim(-60, 250); a.set_ylim(-268, 235)
    a.set_title(title)
    a.set_xticks([]); a.set_yticks([])
    a.plot([150, 150 + MAG * 2], [-238, -238], color='k', lw=5)
    a.text(150 + MAG, -228, r'$2R_\star$ (star $\times 11$)', ha='center', fontsize=17)
cb = fig.colorbar(sc, ax=axs, shrink=0.55, pad=0.01)
cb.set_label(r'$\det J$ = volume / initial volume' + '\n(white: unchanged, red: squeezed, <0: folded)')
fig.savefig(f'{OUT}/star_on_orbit_linear_vs_modal.png', dpi=95, bbox_inches='tight')
print('done')

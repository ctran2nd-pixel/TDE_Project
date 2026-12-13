"""Step 4. Figures: model vs paper (2x2 summary) and why switching at t_TDE fails."""
import sys, json, pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.orbit import Orbit, TMIN
from modal.run import EnergySampler

plt.rcParams.update({'font.size': 17, 'axes.labelsize': 19, 'axes.titlesize': 19, 'legend.fontsize': 14,
                     'xtick.labelsize': 15, 'ytick.labelsize': 15, 'lines.linewidth': 2.4})
A = json.load(open(f'{WORK}/analysis_g64.json'))
res = pickle.load(open(f'{WORK}/runs_g64.pkl', 'rb'))
EC = np.array(A['EC']); DEB = EC[1] - EC[0]; T = np.array(A['times'])
mis = lambda f1, f2: 0.5 * np.abs(np.array(f1) - np.array(f2)).sum() * DEB


def height(f):
    f = np.array(f); M = f.sum() * DEB; mu = (f * EC).sum() * DEB / M
    return f[np.abs(EC - mu) < 0.1].mean()


# ---------------------------------------------------------------- figure 1: model vs paper
fig, ax = plt.subplots(2, 2, figsize=(16, 12.5))
cols = {0: '#1f77b4', 5: '#2ca02c', 10: '#d62728'}
a = ax[0, 0]
for k, c in cols.items():
    a.plot(EC, A['sph_SG'][k], color='k', lw=3.2, alpha=0.35)
    a.plot(EC, A['B'][k], color=c, label=f'{T[k]:.1f} min')
a.plot(EC, A['lin'][10], color='gray', ls='--', label='linear modes only, 35 min')
a.plot(EC, A['freeze'][0], color='purple', ls=':', lw=2.6, label='pertde freeze at $t_{\\rm TDE}$')
a.plot([], [], color='k', lw=3.2, alpha=0.35, label='SPH (paper)')
a.set_xlim(-1.5, 1.5); a.set_ylim(0, 1.25)
a.set_xlabel(r'$\epsilon/\Delta\epsilon$'); a.set_ylabel(r'$dM/d\epsilon$')
a.set_title('self-gravity on (Fig. 2 left)')
a.legend(loc='upper left', frameon=False)

a = ax[0, 1]
if 'D' in A:                                   # only if run_poly.py was run with --noSG
    for k, c in cols.items():
        a.plot(EC, A['sph_noSG'][k], color='k', lw=3.2, alpha=0.35)
        a.plot(EC, A['D'][k], color=c, label=f'{T[k]:.1f} min')
    a.plot([], [], color='k', lw=3.2, alpha=0.35, label='SPH (paper)')
    a.set_xlim(-1.5, 1.5); a.set_ylim(0, 1.25)
    a.set_xlabel(r'$\epsilon/\Delta\epsilon$')
    a.set_title('self-gravity off after pericentre (right)')
    a.legend(loc='upper left', frameon=False)
else:                                          # rms width of dM/d eps against time
    def width(f):
        f = np.array(f); M = f.sum() * DEB; mu = (f * EC).sum() * DEB / M
        return np.sqrt((f * (EC - mu) ** 2).sum() * DEB / M)
    for key, lab, c, ls in [('sph_SG', 'SPH (paper)', 'k', '-'), ('B', 'modal model', '#d62728', '-'),
                            ('cubic', 'cubic model', '#ff7f0e', '-'), ('lin', 'linear modes only', 'gray', '--'),
                            ('freeze', 'pertde freeze at $t_{\\rm TDE}$', 'purple', ':')]:
        a.plot(T, [width(A[key][k]) for k in range(len(T))], color=c, ls=ls, marker='o', ms=6, label=lab,
               alpha=0.5 if key == 'sph_SG' else 1, lw=3.5 if key == 'sph_SG' else 2.4)
    a.set_xlabel('time after pericentre [min]'); a.set_ylabel(r'rms width of $dM/d\epsilon$  [$\Delta\epsilon$]')
    a.set_ylim(0, 0.6); a.legend(frameon=False, loc='lower right')

a = ax[1, 0]
rows = [('B', 'modal model, nonlinear throughout', '#d62728', '-'),
        ('cubic', 'cubic model (earlier)', '#ff7f0e', '-'),
        ('A2', 'switch at det J = 0.5 (−8.5 min)', '#2ca02c', '--'),
        ('lin', 'linear modes only', 'gray', '--'),
        ('freeze', 'pertde freeze at $t_{\\rm TDE}$', 'purple', ':')]
for key, lab, c, ls in rows:
    y = [mis(A['sph_SG'][k], A[key][k]) if A[key][k] is not None else np.nan for k in range(len(T))]
    a.plot(T, y, color=c, ls=ls, marker='o', ms=6, label=lab)
yA = [mis(A['sph_SG'][k], A['A'][k]) if A['A'][k] is not None else np.nan for k in range(len(T))]
a.plot(T, yA, color='brown', ls='-.', marker='x', ms=8, label='switch at $t_{\\rm TDE}$')
a.axvline(A['t_tde'], color='brown', lw=1.2, alpha=0.6)
a.text(A['t_tde'] + 0.5, 0.0115, r'$t_{\rm TDE}$', color='brown')
a.set_yscale('log'); a.set_ylim(0.01, 4.0)
a.set_xlabel('time after pericentre [min]'); a.set_ylabel('mass misplaced vs SPH')
a.legend(loc='upper left', frameon=False, fontsize=12.5, ncol=2)

a = ax[1, 1]
for key, lab, c, ls in [('sph_SG', 'SPH (paper)', 'k', '-'), ('B', 'modal model', '#d62728', '-'),
                        ('cubic', 'cubic model', '#ff7f0e', '-'), ('lin', 'linear modes only', 'gray', '--')]:
    a.plot(T, [height(A[key][k]) for k in range(len(T))], color=c, ls=ls, marker='o', ms=6, label=lab,
           alpha=0.5 if key == 'sph_SG' else 1, lw=3.5 if key == 'sph_SG' else 2.4)
a.set_xlabel('time after pericentre [min]'); a.set_ylabel('central height')
a.legend(frameon=False)
for x, lab in zip(ax.ravel(), 'abcd'):
    x.text(0.97, 0.95, lab, transform=x.transAxes, ha='right', va='top', fontsize=22, weight='bold')
fig.tight_layout()
fig.savefig(f'{OUT}/modal_model_vs_paper.png', dpi=110)
print('fig1 done')

# ---------------------------------------------------------------- figure 2: why the t_TDE switch fails
bg = Background.polytrope(1.5, npts=3000)
basis = pickle.load(open(BASIS, 'rb'))['basis']
S = EnergySampler(bg, basis, npow=15)
_, DX = basis.evaluate(S.a, grad=True)
L = res['lin']; tt = res['t_tde']


def lin_c(t):
    return np.array([np.interp(t, L['t'], L['c'][:, a_]) for a_ in range(L['c'].shape[1])])


def detJ(c):
    J = np.eye(3)[None] + np.einsum('a,aikl->ikl', c, DX)
    return np.linalg.det(J)


tl = np.linspace(-60, 35, 60) / TMIN
md_lin = [detJ(lin_c(t)).min() for t in tl]
Bn = res['B']
fig = plt.figure(figsize=(18, 9.5))
g = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1])
a = fig.add_subplot(g[:, 0])
a.plot(tl * TMIN, md_lin, color='gray', ls='--', label='linear modes\n(pertde stage one)')
a.plot(Bn['t'] * TMIN, Bn['mindet'], color='#d62728', marker='o', ms=5, label='nonlinear modal model')
a.axhline(0, color='k', lw=1)
a.axvline(tt * TMIN, color='brown', lw=1.5); a.text(tt * TMIN + 0.8, 0.9, r'$t_{\rm TDE}$', color='brown', fontsize=20)
a.set_xlim(-60, 40); a.set_ylim(-1.0, 1.05)
a.set_xlabel('time after pericentre [min]'); a.set_ylabel(r'smallest $\det J$ in the star')
a.legend(loc='lower left', frameon=False)
a.text(-58, 0.06, 'below 0: elements pass\nthrough each other', fontsize=14, color='k', va='bottom')
iB = np.argmin(abs(Bn['t'] - tt))
for j, (c, title) in enumerate([(lin_c(tt), r'linear modes at $t_{\rm TDE}$'),
                                 (Bn['c'][iB], 'nonlinear, same time')]):
    x = S.a + np.einsum('a,aik->ik', c, S.XI)
    d = detJ(c)
    # long axis of the cloud in the orbital plane
    X2 = np.cov(x[:, :2].T); ev, U = np.linalg.eigh(X2); e1 = np.array([U[0, 1], U[1, 1], 0.0])
    e2 = np.array([-e1[1], e1[0], 0.0])
    for row, (sel, yv, ylab) in enumerate([(np.abs(x[:, 2]) < 0.1, x @ e2, 'in plane [$R_\\star$]'),
                                           (np.abs(x @ e2) < 0.1, x[:, 2], 'vertical [$R_\\star$]')]):
        a = fig.add_subplot(g[row, j + 1])
        o_ = np.argsort(-d[sel])
        sc = a.scatter((x @ e1)[sel][o_], yv[sel][o_], c=np.clip(d[sel][o_], -1, 1.5), cmap='RdBu',
                       vmin=-1, vmax=1.5, s=4)
        a.set_aspect('equal'); a.set_xlim(-3.3, 3.3); a.set_ylim(-1.5, 1.5)
        a.set_ylabel(ylab, fontsize=15)
        if row == 0:
            a.set_title(title + f'\nfolded mass {100*(d < 0).mean():.0f}%')
            a.text(0.02, 0.9, 'top view', transform=a.transAxes, fontsize=14)
        else:
            a.set_xlabel('along the long axis [$R_\\star$]', fontsize=15)
            a.text(0.02, 0.9, 'side view', transform=a.transAxes, fontsize=14)
cb = fig.colorbar(sc, ax=fig.axes[1:], shrink=0.75, pad=0.02); cb.set_label(r'$\det J$ (volume ratio)')
fig.savefig(f'{OUT}/why_tTDE_switch_fails.png', dpi=105, bbox_inches='tight')
print('fig2 done')

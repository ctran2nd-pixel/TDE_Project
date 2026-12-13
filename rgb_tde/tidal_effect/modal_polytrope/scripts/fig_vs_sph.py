"""Panel-by-panel comparison of the modal model (run B) with the paper's SPH, every 3.5 min."""
import sys, json, pickle, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.orbit import Orbit, TMIN
from modal.run import EnergySampler

plt.rcParams.update({'font.size': 17, 'axes.labelsize': 19, 'legend.fontsize': 16,
                     'xtick.labelsize': 14, 'ytick.labelsize': 14})
res = pickle.load(open(f'{WORK}/runs_g64.pkl', 'rb'))
bg = Background.polytrope(1.5, npts=3000)
basis = pickle.load(open(BASIS, 'rb'))['basis']
S = EnergySampler(bg, basis, npow=19)
orb = Orbit(1.0)
P = json.load(open(SPH))
eps_p = np.array(P['eps']); T = P['times_min']
EDG = np.linspace(-1.5, 1.5, 201); EC = 0.5 * (EDG[1:] + EDG[:-1]); DEB = EDG[1] - EDG[0]


def model_curve(run, tm):
    R = res[run]; i = np.argmin(abs(R['t'] * TMIN - tm))
    e = S.eps(orb(tm / TMIN), R['c'][i], R['cd'][i])
    h, _ = np.histogram(e, bins=EDG); return h / len(e) / DEB


def mis(f_model, f_sph):
    g = np.interp(EC, eps_p, f_sph)
    return 0.5 * np.abs(f_model - g).sum() * DEB


for run, key, title, fname in [('B', 'SG', 'self-gravity on (Fig. 2 left)', 'modal_vs_sph_SG_on.png'),
                               ('D', 'noSG', 'self-gravity switched off at pericentre (Fig. 2 right)',
                                'modal_vs_sph_SG_off.png')]:
    if run not in res:
        continue
    fig, axs = plt.subplots(3, 4, figsize=(20, 13.5), sharex=True, sharey=True)
    ax = axs.ravel()
    mm = []
    for k, tm in enumerate(T):
        a = ax[k]
        fs = np.array(P[key][k]); fm = model_curve(run, tm)
        a.plot(eps_p, fs, color='k', lw=4.5, alpha=0.3, label='SPH, $10^6$ particles')
        if key == 'SG' and tm in P['t4_min']:
            a.plot(eps_p, P['f4_128M'][P['t4_min'].index(tm)], color='k', lw=1.4, ls='--',
                   label='SPH, $1.28\\times10^8$ particles')
        a.plot(EC, fm, color='#d62728', lw=2.2, label='modal model')
        m = mis(fm, fs); mm.append(m)
        a.text(0.04, 0.94, f'{tm:g} min', transform=a.transAxes, fontsize=19, weight='bold', va='top')
        a.text(0.96, 0.94, f'{100*m:.1f}%', transform=a.transAxes, fontsize=17, va='top', ha='right',
               color='#d62728')
        a.set_xlim(-1.5, 1.5); a.set_ylim(0, 1.25)
    a = ax[11]
    a.axis('off')
    h, l = ax[0].get_legend_handles_labels()
    a.legend(h, l, loc='upper left', frameon=False, fontsize=17)
    a.text(0.02, 0.38, 'red number in each panel:\nfraction of mass the model\nputs at the wrong energy',
           transform=a.transAxes, fontsize=16, color='#d62728', va='top')
    for a in axs[-1]:
        a.set_xlabel(r'$\epsilon/\Delta\epsilon$')
    axs[-1, -1].set_xlabel('')
    for a in axs[:, 0]:
        a.set_ylabel(r'$dM/d\epsilon$')
    fig.suptitle(title, fontsize=22, y=0.995)
    fig.tight_layout()
    fig.savefig(f'{OUT}/' + fname, dpi=100)
    print(fname, 'misplaced:', [round(float(x), 3) for x in mm])
